from tone_engine.schemas.audio import AcousticProfile


def explain_profile(profile: AcousticProfile | dict) -> dict:
    """Turn raw DSP measurements into guitarist-friendly explanations and warnings."""
    # Accept either an AcousticProfile model or a plain dict
    data = profile.model_dump(mode="json") if hasattr(profile, "model_dump") else profile
    eq = data["eq_bands"]

    warnings: list[str] = []

    # --- 1. Automatic Sanity Warnings ---
    if eq.get("sub_bass", 0.0) > 0.15:
        pct = round(eq["sub_bass"] * 100)
        warnings.append(
            f"Heavy sub-bass ({pct}% below 80 Hz): this looks like a full mix "
            f"(kick/bass) or bass guitar, not an isolated electric guitar."
        )

    if data["duration_sec"] > 30.0:
        warnings.append(
            f"Long clip ({data['duration_sec']}s): tone may change across song "
            f"sections (verse/chorus/solo). A 10-15s slice is more accurate."
        )
    elif data["duration_sec"] < 2.0:
        warnings.append(
            f"Very short clip ({data['duration_sec']}s): EQ and sustain readings "
            f"may be unstable."
        )

    if data["spectral_rolloff_hz"] > 7500.0:
        warnings.append(
            f"Very high rolloff ({data['spectral_rolloff_hz']} Hz): sounds like a "
            f"raw DI guitar without a cabinet or IR."
        )

    # --- 2. Gain Explanation ---
    stage = data["estimated_gain_stage"]
    gain_pct = round(data["gain_score"] * 100)
    dyn = data["env_dynamic_range_db"]
    kurt = data["kurtosis"]
    bw = data["spectral_bandwidth_hz"]

    if stage == "clean":
        gain_reason = (
            f"Clean ({gain_pct}%): wide volume drop between notes ({dyn} dB range) "
            f"and sharp pick transients (kurtosis {kurt})."
        )
    elif stage == "edge_of_breakup":
        gain_reason = (
            f"Edge of breakup ({gain_pct}%): moderate dynamics ({dyn} dB range) "
            f"with light compression on louder picks."
        )
    elif stage == "crunch":
        gain_reason = (
            f"Crunch ({gain_pct}%): compressed sustain ({dyn} dB range) and "
            f"noticeable harmonic spread ({bw} Hz bandwidth)."
        )
    else:
        gain_reason = (
            f"High gain ({gain_pct}%): loudness barely drops between notes "
            f"({dyn} dB range), heavily flattened waveform (kurtosis {kurt}), "
            f"and wide overtones ({bw} Hz bandwidth)."
        )

    # --- 3. EQ & Mid Character Explanation ---
    # Find the top two strongest guitar bands (ignoring sub_bass/air)
    core_bands = ["bass", "low_mid", "mid", "high_mid", "treble"]
    ranked = sorted(core_bands, key=lambda b: eq.get(b, 0.0), reverse=True)
    top_1, top_2 = ranked[0], ranked[1]

    scoop = data["mid_scoop_score"]
    if scoop <= -0.20:
        mid_feel = "scooped mids"
    elif scoop >= 0.25:
        mid_feel = "mid-forward / vocal mids"
    else:
        mid_feel = "balanced mids"

    eq_reason = (
        f"Most energy sits in {top_1} ({round(eq[top_1] * 100)}%) and "
        f"{top_2} ({round(eq[top_2] * 100)}%) with {mid_feel}."
    )

    # --- 4. Cab & Brightness Explanation ---
    rolloff = data["spectral_rolloff_hz"]
    bright = data["brightness_score"]
    if bright < 0.30:
        cab_feel = "dark / warm"
    elif bright < 0.55:
        cab_feel = "balanced"
    else:
        cab_feel = "bright / biting"

    cab_reason = (
        f"{cab_feel.capitalize()} top end (brightness {round(bright * 100)}%, "
        f"cab rolls off around {round(rolloff)} Hz)."
    )

    summary = f"{stage.replace('_', ' ').capitalize()} tone — {cab_feel} top end with {mid_feel}."

    return {
        "summary": summary,
        "warnings": warnings,
        "reasons": {
            "gain": gain_reason,
            "eq": eq_reason,
            "cab_brightness": cab_reason,
        },
    }


def format_explanation(explanation: dict, title: str = "Tone Report") -> str:
    """Format an explanation dict into a clean, readable terminal block."""
    lines = [
        f"=== {title} ===",
        f"Summary : {explanation['summary']}",
        f"Gain    : {explanation['reasons']['gain']}",
        f"EQ      : {explanation['reasons']['eq']}",
        f"Cab/Top : {explanation['reasons']['cab_brightness']}",
    ]
    if explanation["warnings"]:
        lines.append("Warnings:")
        for w in explanation["warnings"]:
            lines.append(f"  [!] {w}")
    return "\n".join(lines)