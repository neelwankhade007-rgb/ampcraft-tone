import json
from types import SimpleNamespace

import numpy as np

from tone_engine.blueprint import (
    BlueprintExtractor,
    extract_blueprint_rule_based,
    format_blueprint,
    fuse_blueprint_with_dsp,
)
from tone_engine.dsp import analyze_signal, preprocess_signal
from tone_engine.schemas import (
    AmpFamily,
    CabType,
    EQIntent,
    EvidenceItem,
    FxIntent,
    FxType,
    GainStage,
    SongToneBlueprint,
)
from tone_engine.schemas.document import DocumentChunk, RetrievedChunk


def _sample_rag_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="orig-1",
                document_id="doc-orig",
                text=(
                    "Brad Delson recorded Faint using a Mesa Boogie Dual Rectifier "
                    "into a 4x12 Vintage 30 cab with a PRS humbucker guitar and light room reverb."
                ),
                chunk_index=0,
                metadata={
                    "source_uri": "https://guitarworld.com/faint-rig",
                    "source_type": "rig_rundown",
                },
            ),
            rank=1,
            combined_score=0.032,
        ),
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="rec-1",
                document_id="doc-rec",
                text=(
                    "ToneLib GFX preset guide: put a Tube Screamer (T-Scream) in front "
                    "of the Mesa Rect to tighten the low end, with slight mid scoop."
                ),
                chunk_index=0,
                metadata={
                    "source_uri": "https://tonemirror.so/faint-preset",
                    "source_type": "tone_guide",
                },
            ),
            rank=2,
            combined_score=0.030,
        ),
    ]


def test_rule_based_extraction_populates_gear_fx_and_evidence():
    bp = extract_blueprint_rule_based(
        song_title="Faint",
        chunks=_sample_rag_chunks(),
        artist="Linkin Park",
        section="chorus",
    )

    assert isinstance(bp, SongToneBlueprint)
    assert bp.song_title == "Faint"
    assert bp.artist == "Linkin Park"
    assert bp.section == "chorus"
    assert AmpFamily.MESA_RECTIFIER in bp.amp_families
    assert CabType.CAB_4X12_V30 in bp.cab_types
    assert bp.pickup_hint == "humbucker"
    assert bp.gain_stage == GainStage.HIGH_GAIN
    assert bp.eq_intent.mid_bias < 0.0

    fx_types = {fx.fx_type for fx in bp.effects}
    assert FxType.TUBESCREAMER in fx_types
    assert FxType.REVERB_ROOM in fx_types

    source_types = {ev.source_type for ev in bp.evidence}
    assert "rag_original" in source_types
    assert "rag_recreation" in source_types


def test_blueprint_extractor_offline_and_mock_llm():
    chunks = _sample_rag_chunks()

    # Offline rule-based fallback
    offline_ext = BlueprintExtractor()
    bp_rule = offline_ext.extract("Faint", chunks, artist="Linkin Park", use_llm=False)
    assert AmpFamily.MESA_RECTIFIER in bp_rule.amp_families

    # Mock LLM path
    llm_payload = SongToneBlueprint(
        song_title="Faint",
        artist="Linkin Park",
        amp_families=[AmpFamily.MESA_RECTIFIER],
        cab_types=[CabType.CAB_4X12_V30],
        pickup_hint="humbucker",
        gain_stage=GainStage.HIGH_GAIN,
        gain_score=0.84,
        eq_intent=EQIntent(mid_bias=-0.25, cab_brightness="balanced"),
        effects=[FxIntent(fx_type=FxType.TUBESCREAMER, role="tighten_low_end", source="rag")],
        confidence=0.80,
        evidence=[EvidenceItem(claim="Mesa Dual Rectifier", source_type="rag_original", source_ref="guitarworld")],
    )

    class _FakeGroq:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=llm_payload.model_dump_json()))]
            )

    llm_ext = BlueprintExtractor(groq_client=_FakeGroq())
    bp_llm = llm_ext.extract("Faint", chunks, artist="Linkin Park", use_llm=True)
    assert bp_llm.gain_score == 0.84
    assert bp_llm.amp_families == [AmpFamily.MESA_RECTIFIER]


def test_fuse_blueprint_with_dsp_overrides_acoustics_upgrades_fx_and_logs_conflict():
    sr = 44100
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    raw = (
        0.6 * np.sin(2 * np.pi * 110.0 * t)
        + 0.4 * np.sin(2 * np.pi * 220.0 * t)
        + 0.3 * np.sin(2 * np.pi * 330.0 * t)
        + 0.2 * np.sin(2 * np.pi * 660.0 * t)
    )
    dirty_mono = preprocess_signal(np.tanh(8.0 * raw).astype(np.float32), sr=sr)
    # Stereo decorrelated channels so stereo_width_score >= 0.40
    dirty_stereo = np.stack([dirty_mono, np.roll(dirty_mono, 600)], axis=0)
    profile = analyze_signal(dirty_mono, sr=sr, y_stereo=dirty_stereo)

    # Simulate high reverb score on profile to test rag+dsp upgrade
    profile = profile.model_copy(
        update={
            "source_path": "samples/test_dirty.wav",
            "effects": profile.effects.model_copy(update={"reverb_score": 0.58, "space_feel": "room_or_short_reverb"}),
        }
    )

    rag_bp = SongToneBlueprint(
        song_title="Clean Mistake",
        artist="Test Band",
        amp_families=[AmpFamily.FENDER_BLACKFACE],
        cab_types=[CabType.CAB_2X12_OPEN],
        pickup_hint="single_coil",
        gain_stage=GainStage.CLEAN,
        gain_score=0.15,
        effects=[
            FxIntent(fx_type=FxType.REVERB_ROOM, role="ambience", source="rag"),
        ],
        confidence=0.60,
        evidence=[EvidenceItem(claim="Clean Fender", source_type="rag_original", source_ref="interview")],
    )

    fused = fuse_blueprint_with_dsp(rag_bp, profile)

    # Input blueprint is not mutated
    assert rag_bp.gain_stage == GainStage.CLEAN
    assert len(rag_bp.conflicts) == 0

    # Topology preserved from RAG
    assert fused.amp_families == [AmpFamily.FENDER_BLACKFACE]
    assert fused.cab_types == [CabType.CAB_2X12_OPEN]
    assert fused.pickup_hint == "single_coil"

    # Acoustic ground truth from DSP
    assert fused.gain_stage == profile.distortion.estimated_gain_stage
    assert fused.gain_score == profile.distortion.gain_score
    assert fused.tightness_score == profile.distortion.tightness_score
    assert fused.eq_intent.target_eq_bands_db == profile.spectral.eq_bands_db
    assert fused.stereo_width == profile.effects.stereo_feel
    assert fused.confidence > rag_bp.confidence

    # Conflict logged because RAG said clean while DSP measured high_gain
    assert len(fused.conflicts) == 1
    assert "Gain stage conflict" in fused.conflicts[0]

    # Reverb upgraded to rag+dsp; Doubler added from dsp
    fx_map = {fx.fx_type: fx for fx in fused.effects}
    assert fx_map[FxType.REVERB_ROOM].source == "rag+dsp"
    assert FxType.DOUBLER in fx_map
    assert fx_map[FxType.DOUBLER].source == "dsp"

    # DSP evidence added
    assert any(ev.source_type == "dsp" and ev.source_ref == "samples/test_dirty.wav" for ev in fused.evidence)

    # Format sanity check
    formatted = format_blueprint(fused)
    assert "=== SongToneBlueprint: Clean Mistake — Test Band [main] ===" in formatted
    assert "[rag+dsp]" in formatted
    assert "[dsp]" in formatted
    assert "Conflicts  :" in formatted
