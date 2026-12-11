import librosa
import numpy as np
from scipy.stats import kurtosis


def _estimate_even_odd_harmonics(
    y: np.ndarray,
    sr: int = 44100,
    n_fft: int = 4096,
    hop_length: int = 1024,
) -> tuple[float, str]:
    """Compare even (2f, 4f) vs. odd (3f, 5f) harmonic energy on active frames."""
    f0 = librosa.yin(y, fmin=75.0, fmax=660.0, sr=sr, frame_length=n_fft, hop_length=hop_length)
    mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    bin_hz = sr / n_fft

    frame_rms = np.sqrt(np.mean(mag ** 2, axis=0))
    active_thresh = float(np.median(frame_rms))
    num_frames = min(len(f0), mag.shape[1])

    even_energy = 0.0
    odd_energy = 0.0
    valid_frames = 0

    for t in range(num_frames):
        pitch = float(f0[t])
        if frame_rms[t] < active_thresh or not np.isfinite(pitch) or pitch < 75.0 or pitch > 660.0:
            continue

        # Grab peak magnitude within +/- 2 bins of each harmonic (2f..5f)
        harmonics: dict[int, float] = {}
        for h in (2, 3, 4, 5):
            target_hz = pitch * h
            if target_hz >= sr / 2.0 - 2 * bin_hz:
                break
            center = int(round(target_hz / bin_hz))
            lo = max(0, center - 2)
            hi = min(len(freqs), center + 3)
            harmonics[h] = float(np.max(mag[lo:hi, t]))

        if 2 in harmonics and 3 in harmonics:
            even_energy += harmonics[2] + harmonics.get(4, 0.0)
            odd_energy += harmonics[3] + harmonics.get(5, 0.0)
            valid_frames += 1

    if valid_frames < 5 or (even_energy + odd_energy) <= 1e-8:
        return 0.5, "balanced"

    even_ratio = even_energy / (even_energy + odd_energy)
    if even_ratio >= 0.57:
        character = "warm_asymmetric"
    elif even_ratio <= 0.43:
        character = "aggressive_symmetric"
    else:
        character = "balanced"

    return round(float(even_ratio), 3), character


def analyze_distortion(y: np.ndarray, sr: int = 44100) -> dict:
    """Measure gain stage, pick-attack tightness, and clipping harmonic texture."""
    # 1. Calibrated dynamics & gain stage
    rms = float(np.sqrt(np.mean(y ** 2)))
    rms_db = float(20.0 * np.log10(max(rms, 1e-8)))
    peak = float(np.max(np.abs(y)))
    crest_factor_db = float(20.0 * np.log10(max(peak, 1e-8) / max(rms, 1e-8)))

    frame_rms = librosa.feature.rms(y=y)[0]
    frame_rms_db = 20.0 * np.log10(frame_rms + 1e-8)
    env_dyn_db = float(np.percentile(frame_rms_db, 95) - np.percentile(frame_rms_db, 25))
    env_score = float(np.clip((16.0 - env_dyn_db) / 13.0, 0.0, 1.0))

    signal_kurtosis = float(kurtosis(y))
    kurtosis_score = float(np.clip((3.0 - signal_kurtosis) / 3.0, 0.0, 1.0))

    bandwidth_hz = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    bandwidth_score = float(np.clip((bandwidth_hz - 1400.0) / 1600.0, 0.0, 1.0))

    gain_score = float(
        np.clip(
            0.45 * env_score + 0.35 * kurtosis_score + 0.20 * bandwidth_score,
            0.0,
            1.0,
        )
    )

    if gain_score < 0.28:
        gain_stage = "clean"
    elif gain_score < 0.52:
        gain_stage = "edge_of_breakup"
    elif gain_score < 0.75:
        gain_stage = "crunch"
    else:
        gain_stage = "high_gain"

    # 2. Pick attack & tightness via HPSS + onset spike sharpness
    _, y_perc = librosa.effects.hpss(y, margin=(1.0, 2.0))
    perc_rms = float(np.sqrt(np.mean(y_perc ** 2)))
    percussive_ratio = float(np.clip(perc_rms / max(rms, 1e-8), 0.0, 1.0))

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    mean_onset = float(np.mean(onset_env)) + 1e-8
    p95_onset = float(np.percentile(onset_env, 95))
    attack_sharpness = float(p95_onset / mean_onset)

    # Tightness: normalize for realistic guitar HPSS range (0.12 -> 0.35)
    perc_norm = float(np.clip((percussive_ratio - 0.12) / 0.23, 0.0, 1.0))
    sharp_norm = float(np.clip((attack_sharpness - 2.0) / 3.0, 0.0, 1.0))
    tightness_score = float(np.clip(0.55 * perc_norm + 0.45 * sharp_norm, 0.0, 1.0))

    if tightness_score >= 0.62:
        attack_feel = "tight_punchy"
    elif tightness_score >= 0.38:
        attack_feel = "balanced"
    else:
        attack_feel = "smooth_sustained"

    # Only classify clipping symmetry when the signal is actually breaking up
    even_harmonic_ratio, clipping_character = _estimate_even_odd_harmonics(y, sr=sr)
    if gain_stage == "clean":
        clipping_character = "clean_unclipped"

    return {
        "rms_db": round(rms_db, 2),
        "crest_factor_db": round(crest_factor_db, 2),
        "env_dynamic_range_db": round(env_dyn_db, 2),
        "kurtosis": round(signal_kurtosis, 2),
        "spectral_bandwidth_hz": round(bandwidth_hz, 1),
        "gain_score": round(gain_score, 4),
        "estimated_gain_stage": gain_stage,
        "percussive_ratio": round(percussive_ratio, 3),
        "attack_sharpness": round(attack_sharpness, 2),
        "tightness_score": round(tightness_score, 3),
        "attack_feel": attack_feel,
        "even_harmonic_ratio": even_harmonic_ratio,
        "clipping_character": clipping_character,
    }