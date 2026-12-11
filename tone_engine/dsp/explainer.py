from __future__ import annotations

from tone_engine.schemas.audio import AcousticProfile


def explain_profile(profile: AcousticProfile | dict) -> dict:
    """Turn pro-grade DSP measurements into guitarist-friendly explanations and warnings."""
    prof = AcousticProfile.model_validate(profile) if isinstance(profile, dict) else profile
    spec = prof.spectral
    dist = prof.distortion
    fx = prof.effects

    warnings: list[str] = []

    # --- 1. Automatic Sanity Warnings ---
    if spec.raw_sub_bass_ratio > 0.15:
        pct = round(spec.raw_sub_bass_ratio * 100)
        warnings.append(
            f"Heavy sub-bass ({pct}% below 80 Hz): this looks like a full mix "
            f"(kick/bass) or bass guitar, not an isolated electric guitar."
        )

    if prof.duration_sec > 30.0 and prof.analysis_window_sec is None:
        warnings.append(
            f"Long unwindowed clip ({prof.duration_sec}s): tone may change across song "
            f"sections (verse/chorus/solo). Use auto_window_sec or a 10-15s slice."
        )
    elif prof.duration_sec < 2.0:
        warnings.append(
            f"Very short clip ({prof.duration_sec}s): EQ and sustain readings "
            f"may be unstable."
        )

    if spec.cab_rolloff_hz > 7500.0 or spec.cab_rolloff_slope_db_per_oct > -6.0:
        warnings.append(
            f"Raw DI / uncabbed top end (rolloff {spec.cab_rolloff_hz} Hz, "
            f"slope {spec.cab_rolloff_slope_db_per_oct} dB/oct): sounds like a raw DI "
            f"signal without a guitar cabinet or IR."
        )

    # --- 2. Gain & Attack Explanation ---
    stage = dist.estimated_gain_stage.value
    gain_pct = round(dist.gain_score * 100)
    tight_pct = round(dist.tightness_score * 100)
    gain_attack = (
        f"{stage.replace('_', ' ').capitalize()} ({gain_pct}% gain, {dist.env_dynamic_range_db} dB dyn range, "
        f"kurtosis {dist.kurtosis}) | Attack: {dist.attack_feel.replace('_', ' ')} ({tight_pct}% tightness) | "
        f"Clipping: {dist.clipping_character.replace('_', ' ')} (even ratio {dist.even_harmonic_ratio})."
    )

    # --- 3. EQ & Texture Explanation ---
    core_bands = ("bass", "low_mid", "mid", "high_mid", "treble")
    ranked = sorted(core_bands, key=lambda b: spec.eq_bands_db.get(b, -60.0), reverse=True)
    top_1, top_2 = ranked[0], ranked[1]

    if spec.mid_scoop_db <= -3.0:
        mid_feel = f"scooped mids ({spec.mid_scoop_db:+.1f} dB)"
    elif spec.mid_scoop_db >= 2.5:
        mid_feel = f"mid-forward ({spec.mid_scoop_db:+.1f} dB)"
    else:
        mid_feel = f"balanced mids ({spec.mid_scoop_db:+.1f} dB)"

    eq_texture = (
        f"Strongest in {top_1} ({spec.eq_bands_db[top_1]:+.1f} dB) and "
        f"{top_2} ({spec.eq_bands_db[top_2]:+.1f} dB) with {mid_feel}; "
        f"mud={round(spec.mud_score * 100)}%, bite={round(spec.bite_score * 100)}%."
    )

    # --- 4. Cab & Top-End Explanation ---
    cab_top = (
        f"Cab rolls off around {round(spec.cab_rolloff_hz)} Hz "
        f"({spec.cab_rolloff_slope_db_per_oct:.1f} dB/oct slope); "
        f"brightness={round(prof.brightness_score * 100)}%, fizz={round(spec.fizz_score * 100)}%."
    )

    # --- 5. Space & FX Explanation ---
    delay_str = (
        f"delay ~{fx.delay_time_ms} ms (conf {fx.delay_confidence})"
        if fx.delay_detected
        else "no rhythmic delay"
    )
    mod_str = (
        f"{fx.modulation_type.replace('_', ' ')} @ {fx.modulation_rate_hz} Hz"
        if fx.modulation_type != "none"
        else "no LFO mod"
    )
    space_fx = (
        f"{fx.stereo_feel.replace('_', ' ')} (width {round(fx.stereo_width_score * 100)}%), "
        f"{fx.space_feel.replace('_', ' ')} (reverb {round(fx.reverb_score * 100)}%), "
        f"{delay_str}, {mod_str}."
    )

    summary = (
        f"{stage.replace('_', ' ').capitalize()} ({dist.attack_feel.replace('_', ' ')}) — "
        f"{mid_feel}, cab rolloff ~{round(spec.cab_rolloff_hz)} Hz, {fx.space_feel.replace('_', ' ')}."
    )

    return {
        "summary": summary,
        "warnings": warnings,
        "reasons": {
            "gain_attack": gain_attack,
            "eq_texture": eq_texture,
            "cab_top": cab_top,
            "space_fx": space_fx,
        },
    }


def format_explanation(explanation: dict, title: str = "Tone Report") -> str:
    """Format an explanation dict into a clean, readable terminal block."""
    reasons = explanation["reasons"]
    lines = [
        f"=== {title} ===",
        f"Summary    : {explanation['summary']}",
        f"Gain/Attack: {reasons['gain_attack']}",
        f"EQ/Texture : {reasons['eq_texture']}",
        f"Cab/Top    : {reasons['cab_top']}",
        f"Space/FX   : {reasons['space_fx']}",
    ]
    if explanation["warnings"]:
        lines.append("Warnings:")
        for w in explanation["warnings"]:
            lines.append(f"  [!] {w}")
    return "\n".join(lines)
