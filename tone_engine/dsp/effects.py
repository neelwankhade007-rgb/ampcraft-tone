import librosa
import numpy as np


def _analyze_stereo_width(y_stereo: np.ndarray | None) -> dict:
    """Measure stereo width, Mid/Side ratio, and L/R correlation."""
    if y_stereo is None or y_stereo.ndim != 2 or y_stereo.shape[0] < 2:
        return {
            "is_stereo": False,
            "stereo_correlation": 1.0,
            "side_ratio": 0.0,
            "stereo_width_score": 0.0,
            "stereo_feel": "mono",
        }

    left, right = y_stereo[0], y_stereo[1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    mid_rms = float(np.sqrt(np.mean(mid ** 2)))
    side_rms = float(np.sqrt(np.mean(side ** 2)))
    side_ratio = side_rms / max(mid_rms + side_rms, 1e-8)

    # Pearson correlation between Left and Right (+1.0 = identical mono, 0.0 = wide)
    l_std = float(np.std(left))
    r_std = float(np.std(right))
    if l_std > 1e-8 and r_std > 1e-8:
        corr = float(np.corrcoef(left, right)[0, 1])
    else:
        corr = 1.0
    corr = float(np.clip(corr, -1.0, 1.0))

    # Combine side energy and decorrelation into a 0.0 - 1.0 width score
    width_score = float(np.clip(0.55 * (side_ratio / 0.45) + 0.45 * (1.0 - max(corr, 0.0)), 0.0, 1.0))

    if width_score < 0.08:
        feel = "mono"
    elif width_score < 0.35:
        feel = "narrow_stereo"
    elif width_score < 0.68:
        feel = "wide_stereo"
    else:
        feel = "very_wide_or_double_tracked"

    return {
        "is_stereo": True,
        "stereo_correlation": round(corr, 3),
        "side_ratio": round(side_ratio, 3),
        "stereo_width_score": round(width_score, 3),
        "stereo_feel": feel,
    }


def _analyze_reverb(
    y_mono: np.ndarray,
    y_stereo: np.ndarray | None,
    sr: int,
    gain_score: float = 0.0,
) -> dict:
    """Estimate reverb wetness from decay-tail smoothness and stereo tail bloom."""
    hop = 512
    frame_rms = librosa.feature.rms(y=y_mono, frame_length=2048, hop_length=hop)[0]
    frame_db = 20.0 * np.log10(frame_rms + 1e-8)

    # 1. Envelope tail smoothness (post-onset median decay over ~250 ms)
    onsets = librosa.onset.onset_detect(y=y_mono, sr=sr, hop_length=hop, backtrack=False)
    tail_frames = max(2, int(0.25 * sr / hop))
    decay_drops: list[float] = []
    for idx in onsets:
        if idx + tail_frames < len(frame_db):
            peak_db = float(np.max(frame_db[idx : idx + 3]))
            tail_db = float(np.mean(frame_db[idx + tail_frames - 2 : idx + tail_frames + 1]))
            decay_drops.append(max(0.0, peak_db - tail_db))

    if decay_drops:
        median_drop_db = float(np.median(decay_drops))
        # Dry staccato drops fast (~10-18 dB in 250 ms); wet reverb drops slowly (~1-5 dB)
        tail_score = float(np.clip((12.0 - median_drop_db) / 10.0, 0.0, 1.0))
    else:
        median_drop_db = 0.0
        tail_score = 0.5

    # 2. Stereo tail bloom: reverb makes quiet frames wider than loud pick attacks
    stereo_bloom = 0.0
    if y_stereo is not None and y_stereo.ndim == 2 and y_stereo.shape[0] >= 2:
        mid = 0.5 * (y_stereo[0] + y_stereo[1])
        side = 0.5 * (y_stereo[0] - y_stereo[1])
        mid_f = librosa.feature.rms(y=mid, frame_length=2048, hop_length=hop)[0]
        side_f = librosa.feature.rms(y=side, frame_length=2048, hop_length=hop)[0]
        side_f_ratio = side_f / (mid_f + side_f + 1e-8)

        loud_mask = frame_rms >= np.percentile(frame_rms, 75)
        quiet_mask = (frame_rms <= np.percentile(frame_rms, 35)) & (frame_rms >= np.percentile(frame_rms, 10))
        if np.any(loud_mask) and np.any(quiet_mask):
            bloom_diff = float(np.median(side_f_ratio[quiet_mask]) - np.median(side_f_ratio[loud_mask]))
            stereo_bloom = float(np.clip(bloom_diff / 0.15, 0.0, 1.0))

    # High-gain compression flattens 250 ms decay even on bone-dry tracks
    effective_tail = tail_score * (1.0 - 0.65 * float(np.clip(gain_score, 0.0, 1.0)))

    if stereo_bloom > 0.25:
        reverb_score = float(np.clip(0.45 * effective_tail + 0.55 * stereo_bloom, 0.0, 1.0))
    else:
        reverb_score = float(np.clip(0.85 * effective_tail + 0.15 * stereo_bloom, 0.0, 1.0))

    if reverb_score < 0.30:
        space_feel = "dry"
    elif reverb_score < 0.60:
        space_feel = "room_or_short_reverb"
    else:
        space_feel = "wet_reverb"

    return {
        "reverb_score": round(reverb_score, 3),
        "decay_drop_250ms_db": round(median_drop_db, 2),
        "stereo_tail_bloom": round(stereo_bloom, 3),
        "space_feel": space_feel,
    }


def _analyze_delay(y_mono: np.ndarray, sr: int) -> dict:
    """Detect rhythmic echoes / slapback delay via onset-envelope autocorrelation."""
    hop = 512
    onset_env = librosa.onset.onset_strength(y=y_mono, sr=sr, hop_length=hop)
    if len(onset_env) < 30:
        return {"delay_detected": False, "delay_time_ms": None, "delay_confidence": 0.0}

    env = onset_env - np.mean(onset_env)
    denom = float(np.dot(env, env))
    if denom <= 1e-8:
        return {"delay_detected": False, "delay_time_ms": None, "delay_confidence": 0.0}

    autocorr = np.correlate(env, env, mode="full")[len(env) - 1 :] / denom

    # Search realistic guitar delay times: 80 ms (slapback) to 750 ms (long rock delay)
    min_lag = max(1, int(round(0.080 * sr / hop)))
    max_lag = min(len(autocorr) - 1, int(round(0.750 * sr / hop)))
    if max_lag <= min_lag + 2:
        return {"delay_detected": False, "delay_time_ms": None, "delay_confidence": 0.0}

    window = autocorr[min_lag:max_lag]
    best_rel_idx = int(np.argmax(window))
    best_conf = float(np.clip(window[best_rel_idx], 0.0, 1.0))
    best_lag = min_lag + best_rel_idx
    delay_ms = round((best_lag * hop / sr) * 1000.0, 1)

    return {
        "delay_detected": best_conf >= 0.55,
        "delay_time_ms": delay_ms if best_conf >= 0.55 else None,
        "delay_confidence": round(best_conf, 3),
    }


def _lfo_peak(signal_1d: np.ndarray, frame_rate_hz: float) -> tuple[float, float]:
    """Find strongest periodic LFO rate (0.3-8.0 Hz) and its prominence score."""
    if len(signal_1d) < 32:
        return 0.0, 0.0

    x = signal_1d - np.mean(signal_1d)
    if float(np.std(x)) <= 1e-8:
        return 0.0, 0.0

    x = x * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / frame_rate_hz)

    # Inside _lfo_peak: narrow to 1.0 - 8.0 Hz and require prominence > 6.0
    mask = (freqs >= 1.0) & (freqs <= 8.0)
    if not np.any(mask):
        return 0.0, 0.0

    band_spec = spec[mask]
    band_freqs = freqs[mask]
    peak_idx = int(np.argmax(band_spec))
    peak_val = float(band_spec[peak_idx])
    median_val = float(np.median(band_spec)) + 1e-8

    prominence = peak_val / median_val
    score = float(np.clip((prominence - 5.5) / 6.0, 0.0, 1.0))
    return round(float(band_freqs[peak_idx]), 2), round(score, 3)


def _analyze_modulation(y_mono: np.ndarray, sr: int) -> dict:
    """Detect periodic LFO modulation (tremolo vs. chorus/phaser/flanger)."""
    hop = 512
    frame_rate = sr / hop

    rms_env = librosa.feature.rms(y=y_mono, frame_length=2048, hop_length=hop)[0]
    centroid_env = librosa.feature.spectral_centroid(y=y_mono, sr=sr, n_fft=2048, hop_length=hop)[0]

    amp_rate, amp_score = _lfo_peak(rms_env, frame_rate)
    spec_rate, spec_score = _lfo_peak(centroid_env, frame_rate)

    if amp_score >= 0.65 and amp_score >= spec_score:
        mod_type = "tremolo_or_rhythmic_pulse"
        mod_rate, mod_score = amp_rate, amp_score
    elif spec_score >= 0.65:
        mod_type = "chorus_phaser_or_flanger"
        mod_rate, mod_score = spec_rate, spec_score
    else:
        mod_type = "none"
        mod_rate = 0.0
        mod_score = max(amp_score, spec_score)

    return {
        "modulation_type": mod_type,
        "modulation_rate_hz": mod_rate,
        "modulation_score": round(mod_score, 3),
    }


def analyze_effects(
    y_mono: np.ndarray,
    y_stereo: np.ndarray | None = None,
    sr: int = 44100,
    gain_score: float = 0.0,
) -> dict:
    """Analyze stereo width, reverb/space, delay echoes, and LFO modulation."""
    result: dict = {}
    result.update(_analyze_stereo_width(y_stereo))
    result.update(_analyze_reverb(y_mono, y_stereo, sr, gain_score=gain_score))
    result.update(_analyze_delay(y_mono, sr))
    result.update(_analyze_modulation(y_mono, sr))
    return result