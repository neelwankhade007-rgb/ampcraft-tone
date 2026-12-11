from tone_engine.schemas import (
    AmpFamily,
    CabType,
    EQIntent,
    EvidenceItem,
    FxIntent,
    FxType,
    GainStage,
    SongToneBlueprint,
    TranslatedPreset,
)
from tone_engine.translator import ToneTranslator, format_preset


def test_translate_high_gain_mesa_rectifier_onto_tonelib_gfx():
    bp = SongToneBlueprint(
        song_title="Faint",
        artist="Linkin Park",
        section="chorus",
        amp_families=[AmpFamily.MESA_RECTIFIER],
        cab_types=[CabType.CAB_4X12_V30],
        pickup_hint="humbucker",
        gain_stage=GainStage.HIGH_GAIN,
        gain_score=0.84,
        tightness_score=0.72,
        eq_intent=EQIntent(mid_bias=-0.25, high_mid_bias=0.2, cab_brightness="bright"),
        effects=[
            FxIntent(fx_type=FxType.TUBESCREAMER, role="tighten_low_end", intensity="moderate", source="rag"),
        ],
        confidence=0.85,
        evidence=[EvidenceItem(claim="Mesa Dual Rectifier", source_type="rag_original", source_ref="guitarworld")],
    )

    translator = ToneTranslator()
    preset = translator.translate(bp, device_id="tonelib_gfx", user_pickup="humbucker")

    assert isinstance(preset, TranslatedPreset)
    assert preset.device_id == "tonelib_gfx"
    assert preset.device_name == "ToneLib GFX"

    names = [b.display_name for b in preset.signal_chain]
    assert "Mesa Rect" in names
    assert "T-Scream" in names
    assert "Noise Gate" in names
    assert any(b.slot == "CAB_IR" and b.display_name in {'Mesa Rectifier (4x12")', '4x12" Cali v30'} for b in preset.signal_chain)

    # Verify signal-chain slot ordering follows ToneLib GFX slot order
    slot_order = ["DYNAMICS_FILTER", "DRIVE", "AMP", "CAB_IR", "MOD_SFX", "DELAY", "REVERB"]
    indices = [slot_order.index(b.slot) for b in preset.signal_chain]
    assert indices == sorted(indices)

    amp_block = next(b for b in preset.signal_chain if b.slot == "AMP")
    assert amp_block.is_substitution is False
    gain_knob = next(k for k in amp_block.knobs if k.name == "Gain")
    assert gain_knob.min_val <= gain_knob.value <= gain_knob.max_val
    assert "gain_score=0.84" in gain_knob.reason


def test_translate_clean_wide_stereo_reverb_adds_doubler():
    bp = SongToneBlueprint(
        song_title="Clean Intro",
        artist="Test",
        amp_families=[AmpFamily.FENDER_BLACKFACE, AmpFamily.ROLAND_JC],
        cab_types=[CabType.CAB_2X12_OPEN],
        pickup_hint="single_coil",
        gain_stage=GainStage.CLEAN,
        gain_score=0.15,
        eq_intent=EQIntent(cab_brightness="bright"),
        effects=[
            FxIntent(fx_type=FxType.REVERB_HALL, role="ambience", intensity="moderate", source="rag+dsp"),
        ],
        stereo_width="wide_stereo",
        confidence=0.80,
    )

    preset = ToneTranslator().translate(bp, device_id="tonelib_gfx", user_pickup="single_coil")
    names = [b.display_name for b in preset.signal_chain]
    assert any(n in ("Fd Twin", "Fd Deluxe", "Jc Clean") for n in names)
    assert "Doubler" in names
    assert any(b.slot == "REVERB" for b in preset.signal_chain)
    assert "Noise Gate" not in names


def test_translate_pickup_mismatch_inserts_pickup_mode():
    bp = SongToneBlueprint(
        song_title="Strat Track",
        amp_families=[AmpFamily.FENDER_BLACKFACE],
        cab_types=[CabType.CAB_1X12_OPEN],
        pickup_hint="single_coil",
        gain_stage=GainStage.CLEAN,
        gain_score=0.20,
    )

    preset = ToneTranslator().translate(bp, device_id="tonelib_gfx", user_pickup="humbucker")
    psim = next((b for b in preset.signal_chain if b.model_id == "pickup_mode"), None)
    assert psim is not None
    assert psim.display_name == "Pickup Mode"
    assert "humbucker" in psim.selection_reason
    assert "single_coil" in psim.selection_reason


def test_translate_unsupported_amp_family_substitutes_with_explanation():
    bp = SongToneBlueprint(
        song_title="5150 Metal",
        amp_families=[AmpFamily.PEAVEY_5150],
        cab_types=[CabType.CAB_4X12_MODERN],
        gain_stage=GainStage.HIGH_GAIN,
        gain_score=0.85,
    )

    preset = ToneTranslator().translate(bp, device_id="tonelib_gfx")
    amp_block = next(b for b in preset.signal_chain if b.slot == "AMP")
    assert amp_block.is_substitution is True
    assert "peavey_5150" in amp_block.selection_reason
    assert "Substituted" in amp_block.selection_reason


def test_format_preset_produces_readable_sheet():
    bp = SongToneBlueprint(
        song_title="Faint",
        artist="Linkin Park",
        amp_families=[AmpFamily.MESA_RECTIFIER],
        cab_types=[CabType.CAB_4X12_V30],
        gain_stage=GainStage.HIGH_GAIN,
        gain_score=0.84,
        conflicts=["Sample conflict"],
        evidence=[EvidenceItem(claim="Mesa Rect", source_type="rag_original", source_ref="doc")],
    )
    preset = ToneTranslator().translate(bp, device_id="tonelib_gfx")
    output = format_preset(preset)

    assert "=== ToneLib GFX Preset: Faint — Linkin Park [main] ===" in output
    assert "Mesa Rect" in output
    assert "Gain:" in output
    assert "Why:" in output
    assert "Quirks & Tips:" in output
    assert "RAG vs DSP Conflicts:" in output


def test_post_cab_ordering_studio_eq_sliders_ts_boost_and_hall_reverb():
    from tone_engine.blueprint.fusion import NEUTRAL_GUITAR_CAB_DB

    # Simulate a distorted guitar profile with -12.6 dB treble (normal cab rolloff)
    # and +3.5 dB extra mid push vs neutral cab
    target_eq_db = {
        "sub_bass": -25.0,
        "bass": NEUTRAL_GUITAR_CAB_DB["bass"] + 0.5,
        "low_mid": NEUTRAL_GUITAR_CAB_DB["low_mid"] + 0.5,
        "mid": NEUTRAL_GUITAR_CAB_DB["mid"] + 3.5,
        "high_mid": NEUTRAL_GUITAR_CAB_DB["high_mid"] + 1.0,
        "treble": -12.6,  # +1.4 dB vs neutral (-14.0 dB)
        "air": -30.0,
    }
    treble_bias = round((target_eq_db["treble"] - NEUTRAL_GUITAR_CAB_DB["treble"]) / 8.0, 3)
    mid_bias = round((target_eq_db["mid"] - NEUTRAL_GUITAR_CAB_DB["mid"]) / 8.0, 3)

    bp = SongToneBlueprint(
        song_title="Calibration Check",
        artist="Test",
        amp_families=[AmpFamily.MESA_RECTIFIER],
        cab_types=[CabType.CAB_4X12_V30],
        gain_stage=GainStage.HIGH_GAIN,
        gain_score=0.80,
        tightness_score=0.70,
        stereo_width="wide_stereo",
        eq_intent=EQIntent(
            mid_bias=mid_bias,
            treble_bias=treble_bias,
            target_eq_bands_db=target_eq_db,
            cab_brightness="balanced",
        ),
        effects=[
            FxIntent(fx_type=FxType.TUBESCREAMER, role="tighten_low_end", intensity="subtle", source="rag"),
            FxIntent(fx_type=FxType.REVERB_HALL, role="ambience", intensity="moderate", source="dsp"),
        ],
    )

    preset = ToneTranslator().translate(bp, device_id="tonelib_gfx")
    ids = [b.model_id for b in preset.signal_chain]

    # 1. Studio EQ and Doubler must appear AFTER CAB_IR
    cab_idx = next(i for i, b in enumerate(preset.signal_chain) if b.slot == "CAB_IR")
    assert "studio_eq" in ids and "doubler" in ids
    assert ids.index("studio_eq") > cab_idx
    assert ids.index("doubler") > cab_idx

    # 2. T-Scream tighten_low_end recipe: Drive <= 2.0, Level >= 7.0
    ts_block = next(b for b in preset.signal_chain if b.model_id == "t_scream")
    ts_knobs = {k.name: k.value for k in ts_block.knobs}
    assert ts_knobs["Drive"] <= 2.0
    assert ts_knobs["Level"] >= 7.0

    # 3. Studio EQ 1kHz slider reflects +3.5 dB mid boost (non-zero)
    eq_block = next(b for b in preset.signal_chain if b.model_id == "studio_eq")
    eq_knobs = {k.name: k.value for k in eq_block.knobs}
    assert eq_knobs["1kHz"] == 3.5

    # 4. Natural -12.6 dB cab rolloff does NOT crush amp Treble below 4.5
    amp_block = next(b for b in preset.signal_chain if b.slot == "AMP")
    amp_knobs = {k.name: k.value for k in amp_block.knobs}
    assert amp_knobs["Treble"] >= 4.5

    # 5. Standard Hall reverb preferred over Canyon/Arena
    rvb_block = next(b for b in preset.signal_chain if b.slot == "REVERB")
    assert rvb_block.model_id in ("hd_hall_rvb", "hall_rvb")
