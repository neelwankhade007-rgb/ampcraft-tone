from __future__ import annotations

from tone_engine.schemas.audio import AcousticProfile, GainStage
from tone_engine.schemas.blueprint import (
    EQIntent,
    EvidenceItem,
    FxIntent,
    SongToneBlueprint,
)
from tone_engine.schemas.gear import FxType

_GAIN_STAGE_ORDER = {
    GainStage.CLEAN: 0,
    GainStage.EDGE_OF_BREAKUP: 1,
    GainStage.CRUNCH: 2,
    GainStage.HIGH_GAIN: 3,
}

NEUTRAL_GUITAR_CAB_DB: dict[str, float] = {
    "bass": 3.0,
    "low_mid": 4.0,
    "mid": 3.5,
    "high_mid": -1.0,
    "treble": -14.0,
}


def _db_to_bias(band: str, db_val: float) -> float:
    neutral = NEUTRAL_GUITAR_CAB_DB.get(band, 0.0)
    return round(max(-1.0, min(1.0, (db_val - neutral) / 8.0)), 3)


def _merge_fx(
    effects: list[FxIntent],
    fx_type: FxType,
    role: str,
    intensity: str,
    notes: str,
    family_prefix: str | None = None,
) -> None:
    for idx, existing in enumerate(effects):
        same_type = existing.fx_type == fx_type
        same_family = (
            family_prefix is not None
            and existing.fx_type.value.startswith(family_prefix)
        )
        if same_type or same_family:
            merged_notes = (
                f"{existing.notes}; {notes}".strip("; ")
                if existing.notes
                else notes
            )
            effects[idx] = existing.model_copy(
                update={"source": "rag+dsp", "notes": merged_notes}
            )
            return

    effects.append(
        FxIntent(
            fx_type=fx_type,
            role=role,
            intensity=intensity,
            notes=notes,
            source="dsp",
        )
    )


def fuse_blueprint_with_dsp(
    blueprint: SongToneBlueprint,
    profile: AcousticProfile,
) -> SongToneBlueprint:
    """Fuse RAG topology (amps/cabs/pickups) with DSP acoustic ground truth."""
    dist = profile.distortion
    spec = profile.spectral
    fx = profile.effects

    conflicts = list(blueprint.conflicts)
    rag_idx = _GAIN_STAGE_ORDER[blueprint.gain_stage]
    dsp_idx = _GAIN_STAGE_ORDER[dist.estimated_gain_stage]
    if abs(rag_idx - dsp_idx) >= 2:
        conflicts.append(
            f"Gain stage conflict: RAG suggested '{blueprint.gain_stage.value}', "
            f"while DSP audio measured '{dist.estimated_gain_stage.value}' "
            f"(gain_score={dist.gain_score:.2f})."
        )

    eq_db = spec.eq_bands_db
    if spec.cab_rolloff_hz < 3400.0:
        cab_brightness = "dark"
    elif spec.cab_rolloff_hz > 4500.0:
        cab_brightness = "bright"
    else:
        cab_brightness = "balanced"

    fused_eq = EQIntent(
        bass_bias=_db_to_bias("bass", eq_db.get("bass", NEUTRAL_GUITAR_CAB_DB["bass"])),
        low_mid_bias=_db_to_bias("low_mid", eq_db.get("low_mid", NEUTRAL_GUITAR_CAB_DB["low_mid"])),
        mid_bias=_db_to_bias("mid", eq_db.get("mid", NEUTRAL_GUITAR_CAB_DB["mid"])),
        high_mid_bias=_db_to_bias("high_mid", eq_db.get("high_mid", NEUTRAL_GUITAR_CAB_DB["high_mid"])),
        treble_bias=_db_to_bias("treble", eq_db.get("treble", NEUTRAL_GUITAR_CAB_DB["treble"])),
        target_eq_bands_db=dict(eq_db),
        cab_brightness=cab_brightness,
    )

    fused_effects = [item.model_copy() for item in blueprint.effects]

    if fx.reverb_score >= 0.45:
        rvb_type = FxType.REVERB_HALL if fx.reverb_score >= 0.65 else FxType.REVERB_ROOM
        rvb_intensity = "heavy" if fx.reverb_score >= 0.70 else "moderate"
        _merge_fx(
            fused_effects,
            fx_type=rvb_type,
            role="ambience",
            intensity=rvb_intensity,
            notes=f"DSP reverb_score={fx.reverb_score:.2f} ({fx.space_feel})",
            family_prefix="reverb_",
        )

    if fx.delay_detected:
        _merge_fx(
            fused_effects,
            fx_type=FxType.DELAY_DIGITAL,
            role="ambience",
            intensity="moderate",
            notes=f"DSP delay ~{fx.delay_time_ms} ms (conf={fx.delay_confidence:.2f})",
            family_prefix="delay_",
        )

    if fx.modulation_type != "none":
        mod_type = (
            FxType.TREMOLO
            if "tremolo" in fx.modulation_type
            else FxType.CHORUS
        )
        _merge_fx(
            fused_effects,
            fx_type=mod_type,
            role="modulation",
            intensity="moderate",
            notes=f"DSP {fx.modulation_type} @ {fx.modulation_rate_hz} Hz",
        )

    if fx.stereo_width_score >= 0.40:
        width_intensity = "heavy" if fx.stereo_width_score >= 0.70 else "moderate"
        _merge_fx(
            fused_effects,
            fx_type=FxType.DOUBLER,
            role="stereo_width",
            intensity=width_intensity,
            notes=f"DSP stereo_width={fx.stereo_width_score:.2f} ({fx.stereo_feel})",
        )

    fused_evidence = [item.model_copy() for item in blueprint.evidence]
    fused_evidence.append(
        EvidenceItem(
            claim=(
                f"DSP audio: {dist.estimated_gain_stage.value} (gain={dist.gain_score:.2f}, "
                f"tightness={dist.tightness_score:.2f}), cab rolloff={spec.cab_rolloff_hz} Hz, "
                f"stereo={fx.stereo_feel}"
            ),
            source_type="dsp",
            source_ref=profile.source_path or "audio_stem",
        )
    )

    fused_confidence = round(min(1.0, max(blueprint.confidence, 0.50) + 0.25), 2)

    return blueprint.model_copy(
        update={
            "gain_stage": dist.estimated_gain_stage,
            "gain_score": dist.gain_score,
            "tightness_score": dist.tightness_score,
            "eq_intent": fused_eq,
            "effects": fused_effects,
            "stereo_width": fx.stereo_feel,
            "confidence": fused_confidence,
            "evidence": fused_evidence,
            "conflicts": conflicts,
        }
    )


def format_blueprint(blueprint: SongToneBlueprint) -> str:
    """Format a SongToneBlueprint into a clean, explainable terminal report."""
    header = f"=== SongToneBlueprint: {blueprint.song_title}"
    if blueprint.artist:
        header += f" — {blueprint.artist}"
    header += f" [{blueprint.section}] ==="

    amps = ", ".join(a.value for a in blueprint.amp_families) or "unspecified"
    cabs = ", ".join(c.value for c in blueprint.cab_types) or "unspecified"

    eq = blueprint.eq_intent
    eq_str = (
        f"bass={eq.bass_bias:+.2f}, low_mid={eq.low_mid_bias:+.2f}, "
        f"mid={eq.mid_bias:+.2f}, high_mid={eq.high_mid_bias:+.2f}, "
        f"treble={eq.treble_bias:+.2f} | cab={eq.cab_brightness}"
    )

    lines = [
        header,
        f"Confidence : {round(blueprint.confidence * 100)}%",
        f"Gear Target: amps=[{amps}] | cabs=[{cabs}] | pickup={blueprint.pickup_hint}",
        (
            f"Gain/Feel  : {blueprint.gain_stage.value} (gain={blueprint.gain_score:.2f}, "
            f"tightness={blueprint.tightness_score:.2f}) | stereo={blueprint.stereo_width}"
        ),
        f"EQ Intent  : {eq_str}",
        "FX Chain   :",
    ]

    if blueprint.effects:
        for fx in blueprint.effects:
            note_part = f" — {fx.notes}" if fx.notes else ""
            lines.append(
                f"  - [{fx.source}] {fx.fx_type.value} ({fx.role}, {fx.intensity}){note_part}"
            )
    else:
        lines.append("  - (none)")

    lines.append(f"Evidence   : {len(blueprint.evidence)} item(s)")
    for ev in blueprint.evidence:
        lines.append(f"  * [{ev.source_type}] ({ev.source_ref}) {ev.claim}")

    if blueprint.conflicts:
        lines.append("Conflicts  :")
        for c in blueprint.conflicts:
            lines.append(f"  [!] {c}")

    return "\n".join(lines)
