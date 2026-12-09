from tone_engine.dsp.features import EQ_BANDS
from tone_engine.schemas.audio import AcousticProfile, ToneComparison


# Minimum gaps required before suggesting a knob change
EQ_THRESHOLD = 0.05
GAIN_THRESHOLD = 0.10
BRIGHTNESS_THRESHOLD = 0.10


def compare_profiles(
    target: AcousticProfile | dict,
    current: AcousticProfile | dict,
) -> ToneComparison:
    """Compare a target song profile against your current rig's profile."""
    target_profile = (
        AcousticProfile.model_validate(target) if isinstance(target, dict) else target
    )
    current_profile = (
        AcousticProfile.model_validate(current) if isinstance(current, dict) else current
    )

    target_eq = target_profile.eq_bands.model_dump()
    current_eq = current_profile.eq_bands.model_dump()

    # 1. Band-by-band deltas (positive = boost it, negative = cut it)
    band_deltas: dict[str, float] = {}
    for band in EQ_BANDS:
        delta = target_eq.get(band, 0.0) - current_eq.get(band, 0.0)
        band_deltas[band] = round(delta, 4)

    gain_delta = round(target_profile.gain_score - current_profile.gain_score, 4)
    brightness_delta = round(
        target_profile.brightness_score - current_profile.brightness_score, 4
    )

    # 2. Similarity score (0.0 to 100.0)
    # Sum of |band_deltas| is between 0.0 and 2.0, so dividing by 2.0 scales it to 0.0 - 1.0
    eq_error = sum(abs(v) for v in band_deltas.values()) / 2.0
    gain_error = min(abs(gain_delta), 1.0)
    brightness_error = min(abs(brightness_delta), 1.0)

    weighted_error = (0.55 * eq_error) + (0.30 * gain_error) + (0.15 * brightness_error)
    similarity_score = round(max(0.0, min(100.0, (1.0 - weighted_error) * 100.0)), 2)

    # 3. Actionable recommendations
    recommendations: list[str] = []

    target_stage = target_profile.estimated_gain_stage.value
    current_stage = current_profile.estimated_gain_stage.value

    if gain_delta > GAIN_THRESHOLD:
        recommendations.append(
            f"Increase gain / overdrive (target is '{target_stage}', "
            f"current is '{current_stage}')."
        )
    elif gain_delta < -GAIN_THRESHOLD:
        recommendations.append(
            f"Reduce gain / clean up the amp (target is '{target_stage}', "
            f"current is '{current_stage}')."
        )

    if band_deltas["bass"] > EQ_THRESHOLD:
        recommendations.append("Boost Bass (80-250 Hz) for more low-end weight.")
    elif band_deltas["bass"] < -EQ_THRESHOLD:
        recommendations.append("Cut Bass (80-250 Hz) to tighten up the low end.")

    if band_deltas["low_mid"] > EQ_THRESHOLD:
        recommendations.append("Boost Low-Mids (250-600 Hz) for more body and warmth.")
    elif band_deltas["low_mid"] < -EQ_THRESHOLD:
        recommendations.append("Cut Low-Mids (250-600 Hz) to remove muddiness.")

    if band_deltas["mid"] > EQ_THRESHOLD:
        recommendations.append("Boost Mids (600-1600 Hz) so the guitar cuts through more.")
    elif band_deltas["mid"] < -EQ_THRESHOLD:
        recommendations.append("Scoop / cut Mids (600-1600 Hz) for a more hollowed-out sound.")

    if band_deltas["high_mid"] > EQ_THRESHOLD:
        recommendations.append("Boost High-Mids (1.6-4 kHz) for more bite and pick attack.")
    elif band_deltas["high_mid"] < -EQ_THRESHOLD:
        recommendations.append("Tame High-Mids (1.6-4 kHz) to reduce harshness.")

    if band_deltas["treble"] > EQ_THRESHOLD or brightness_delta > BRIGHTNESS_THRESHOLD:
        recommendations.append("Increase Treble / Presence (4-8 kHz) or try a brighter cab/IR.")
    elif band_deltas["treble"] < -EQ_THRESHOLD or brightness_delta < -BRIGHTNESS_THRESHOLD:
        recommendations.append("Roll back Treble / Presence (4-8 kHz) or try a darker cab/IR.")

    if not recommendations:
        recommendations.append("Tone is already closely matched — only minor tweaks by ear needed.")

    return ToneComparison(
        similarity_score=similarity_score,
        band_deltas=band_deltas,
        gain_delta=gain_delta,
        brightness_delta=brightness_delta,
        recommendations=recommendations,
    )
