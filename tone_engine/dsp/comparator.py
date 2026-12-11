from __future__ import annotations

import math

from tone_engine.dsp.spectral import THIRD_OCTAVE_HZ
from tone_engine.schemas.audio import AcousticProfile, ToneComparison

EQ_DB_THRESHOLD = 2.5
GAIN_THRESHOLD = 0.12
TIGHTNESS_THRESHOLD = 0.20
REVERB_THRESHOLD = 0.20
STEREO_WIDTH_THRESHOLD = 0.20
CAB_ROLLOFF_THRESHOLD_HZ = 600.0

_CORE_EQ_BANDS = ("bass", "low_mid", "mid", "high_mid", "treble", "air")
_BAND_LABELS = {
    "bass": ("Bass", "80-250 Hz"),
    "low_mid": ("Low-Mids", "250-600 Hz"),
    "mid": ("Mids", "600-1600 Hz"),
    "high_mid": ("High-Mids", "1.6-4 kHz"),
    "treble": ("Treble / Presence", "4-8 kHz"),
    "air": ("Air / Fizz", "8-16 kHz"),
}
_RMSE_BAND_KEYS = [f"{fc}Hz" for fc in THIRD_OCTAVE_HZ if 80 <= fc <= 8000]


def compare_profiles(
    target: AcousticProfile | dict,
    current: AcousticProfile | dict,
) -> ToneComparison:
    """Compare a target song profile against your current rig's profile."""
    t_prof = AcousticProfile.model_validate(target) if isinstance(target, dict) else target
    c_prof = AcousticProfile.model_validate(current) if isinstance(current, dict) else current

    # 1. Band-by-band dB deltas (target - current)
    band_deltas_db: dict[str, float] = {
        band: round(
            t_prof.spectral.eq_bands_db.get(band, 0.0)
            - c_prof.spectral.eq_bands_db.get(band, 0.0),
            2,
        )
        for band in _CORE_EQ_BANDS
    }

    # 2. 1/3-octave EQ curve RMSE (80 Hz - 8000 Hz)
    sq_diffs = [
        (
            t_prof.spectral.third_octave_db.get(k, 0.0)
            - c_prof.spectral.third_octave_db.get(k, 0.0)
        )
        ** 2
        for k in _RMSE_BAND_KEYS
    ]
    eq_rmse_db = round(math.sqrt(sum(sq_diffs) / max(len(sq_diffs), 1)), 2)

    # 3. Core parameter deltas
    gain_delta = round(t_prof.distortion.gain_score - c_prof.distortion.gain_score, 4)
    tightness_delta = round(
        t_prof.distortion.tightness_score - c_prof.distortion.tightness_score, 4
    )
    reverb_delta = round(t_prof.effects.reverb_score - c_prof.effects.reverb_score, 4)
    stereo_width_delta = round(
        t_prof.effects.stereo_width_score - c_prof.effects.stereo_width_score, 4
    )
    cab_rolloff_delta_hz = round(
        t_prof.spectral.cab_rolloff_hz - c_prof.spectral.cab_rolloff_hz, 1
    )

    # 4. Weighted similarity score (0.0 to 100.0)
    eq_error = min(eq_rmse_db / 12.0, 1.0)
    gain_tightness_error = 0.70 * min(abs(gain_delta), 1.0) + 0.30 * min(
        abs(tightness_delta), 1.0
    )
    cab_texture_error = (
        0.50 * min(abs(cab_rolloff_delta_hz) / 3000.0, 1.0)
        + 0.25 * min(abs(t_prof.spectral.bite_score - c_prof.spectral.bite_score), 1.0)
        + 0.25 * min(abs(t_prof.spectral.mud_score - c_prof.spectral.mud_score), 1.0)
    )
    space_width_error = 0.60 * min(abs(reverb_delta), 1.0) + 0.40 * min(
        abs(stereo_width_delta), 1.0
    )

    weighted_error = (
        0.45 * eq_error
        + 0.25 * gain_tightness_error
        + 0.15 * cab_texture_error
        + 0.15 * space_width_error
    )
    similarity_score = round(max(0.0, min(100.0, (1.0 - weighted_error) * 100.0)), 2)

    # 5. Actionable guitarist recommendations
    recommendations: list[str] = []

    t_stage = t_prof.distortion.estimated_gain_stage.value
    c_stage = c_prof.distortion.estimated_gain_stage.value
    if gain_delta >= GAIN_THRESHOLD:
        recommendations.append(
            f"Increase gain / overdrive (+{gain_delta:.2f}; target is '{t_stage}', current is '{c_stage}')."
        )
    elif gain_delta <= -GAIN_THRESHOLD:
        recommendations.append(
            f"Reduce gain / clean up the amp ({gain_delta:.2f}; target is '{t_stage}', current is '{c_stage}')."
        )

    if tightness_delta >= TIGHTNESS_THRESHOLD:
        recommendations.append(
            f"Tighten low-end attack (+{tightness_delta:.2f} tightness): consider a Tube Screamer boost or tighter pick attack."
        )
    elif tightness_delta <= -TIGHTNESS_THRESHOLD:
        recommendations.append(
            f"Soften attack / add sustain ({tightness_delta:.2f} tightness): ease off pre-EQ cuts or add compression."
        )

    for band in _CORE_EQ_BANDS:
        if band == "air" and max(
            t_prof.spectral.eq_bands_db.get("air", -60.0),
            c_prof.spectral.eq_bands_db.get("air", -60.0),
        ) <= -22.0:
            continue
        delta_db = band_deltas_db[band]
        name, freq_range = _BAND_LABELS[band]
        if delta_db >= EQ_DB_THRESHOLD:
            recommendations.append(f"Boost {name} ({freq_range}) by ~+{delta_db:.1f} dB.")
        elif delta_db <= -EQ_DB_THRESHOLD:
            recommendations.append(f"Cut {name} ({freq_range}) by ~{abs(delta_db):.1f} dB.")

    if cab_rolloff_delta_hz >= CAB_ROLLOFF_THRESHOLD_HZ:
        recommendations.append(
            f"Open up top-end cab rolloff (+{cab_rolloff_delta_hz:.0f} Hz): try a brighter cab/IR or brighter mic position."
        )
    elif cab_rolloff_delta_hz <= -CAB_ROLLOFF_THRESHOLD_HZ:
        recommendations.append(
            f"Warm up cab rolloff ({cab_rolloff_delta_hz:.0f} Hz): try a darker cab/IR or move mic off-axis."
        )

    if reverb_delta >= REVERB_THRESHOLD:
        recommendations.append(
            f"Add room/reverb wetness (+{reverb_delta:.2f}; target is '{t_prof.effects.space_feel}')."
        )
    elif reverb_delta <= -REVERB_THRESHOLD:
        recommendations.append(
            f"Reduce reverb mix ({reverb_delta:.2f}; target is '{t_prof.effects.space_feel}')."
        )

    if stereo_width_delta >= STEREO_WIDTH_THRESHOLD:
        recommendations.append(
            f"Widen stereo image (+{stereo_width_delta:.2f}; target is '{t_prof.effects.stereo_feel}')."
        )
    elif stereo_width_delta <= -STEREO_WIDTH_THRESHOLD:
        recommendations.append(
            f"Narrow stereo width ({stereo_width_delta:.2f}; target is '{t_prof.effects.stereo_feel}')."
        )

    if not recommendations:
        recommendations.append(
            "Tone is already closely matched — only minor tweaks by ear needed."
        )

    return ToneComparison(
        similarity_score=similarity_score,
        eq_rmse_db=eq_rmse_db,
        band_deltas_db=band_deltas_db,
        gain_delta=gain_delta,
        tightness_delta=tightness_delta,
        reverb_delta=reverb_delta,
        stereo_width_delta=stereo_width_delta,
        cab_rolloff_delta_hz=cab_rolloff_delta_hz,
        recommendations=recommendations,
    )
