import librosa
import numpy as np


# Standard ISO 1/3-octave center frequencies (24 bands covering guitar & cab range)
THIRD_OCTAVE_HZ = [
    63, 80, 100, 125, 160, 200, 250, 315,
    400, 500, 630, 800, 1000, 1250, 1600, 2000,
    2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500,
]

GUITAR_EQ_BANDS = {
    "sub_bass": (20.0, 80.0),
    "bass": (80.0, 250.0),
    "low_mid": (250.0, 600.0),
    "mid": (600.0, 1600.0),
    "high_mid": (1600.0, 4000.0),
    "treble": (4000.0, 8000.0),
    "air": (8000.0, 16000.0),
}


def compute_cepstral_envelope(
    avg_spec_db: np.ndarray,
    n_fft: int = 4096,
    lifter_order: int = 32,
) -> np.ndarray:
    """Smooth out individual note harmonics to isolate the amp + cab EQ curve."""
    cepstrum = np.fft.irfft(avg_spec_db, n=n_fft)

    # Symmetric low-pass lifter with a smooth cosine taper
    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[0] = 1.0
    half_cut = lifter_order // 2
    for k in range(1, lifter_order):
        if k < half_cut:
            w = 1.0
        else:
            w = 0.5 * (1.0 + np.cos(np.pi * (k - half_cut) / (lifter_order - half_cut)))
        lifter[k] = w
        lifter[n_fft - k] = w

    envelope_db = np.fft.rfft(cepstrum * lifter).real
    return envelope_db


def _band_mean_db(freqs: np.ndarray, curve_db: np.ndarray, low_hz: float, high_hz: float) -> float:
    """Average dB value of a spectral curve inside [low_hz, high_hz]."""
    mask = (freqs >= low_hz) & (freqs < high_hz)
    if not np.any(mask):
        return -60.0
    return float(np.mean(curve_db[mask]))


def analyze_spectrum(
    y: np.ndarray,
    sr: int = 44100,
    n_fft: int = 4096,
    hop_length: int = 1024,
    lifter_order: int = 32,
) -> dict:
    """Extract note-independent dB EQ curve, cab rolloff, and tonal texture."""
    # 1. STFT on active playing frames only (ignores quiet pauses)
    mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    frame_energy = np.sqrt(np.mean(mag ** 2, axis=0))
    active_mask = frame_energy >= np.median(frame_energy)
    if not np.any(active_mask):
        active_mask = np.ones_like(frame_energy, dtype=bool)

    mag_db = 20.0 * np.log10(np.maximum(mag[:, active_mask], 1e-7))
    avg_spec_db = np.mean(mag_db, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # 2. Cepstral cab envelope (removes note pitch spikes)
    envelope_db = compute_cepstral_envelope(avg_spec_db, n_fft=n_fft, lifter_order=lifter_order)

    # 3. Center around 0.0 dB using the core guitar range (100-5000 Hz)
    ref_db = _band_mean_db(freqs, envelope_db, 100.0, 5000.0)
    rel_env_db = envelope_db - ref_db

    # 4. 24-band 1/3-octave EQ curve (in relative dB)
    third_octave_db: dict[str, float] = {}
    band_ratio = 2.0 ** (1.0 / 6.0)
    for fc in THIRD_OCTAVE_HZ:
        val = _band_mean_db(freqs, rel_env_db, fc / band_ratio, fc * band_ratio)
        third_octave_db[f"{fc}Hz"] = round(val, 2)

    # 5. 7-band guitarist EQ summary (in relative dB)
    eq_bands_db = {
        name: round(_band_mean_db(freqs, rel_env_db, low, high), 2)
        for name, (low, high) in GUITAR_EQ_BANDS.items()
    }

    # 6. Cab rolloff frequency (-12 dB drop from midrange peak) & slope (3-8 kHz)
    mid_mask = (freqs >= 300.0) & (freqs <= 3000.0)
    mid_indices = np.where(mid_mask)[0]
    peak_idx = mid_indices[int(np.argmax(rel_env_db[mid_indices]))]
    peak_db = float(rel_env_db[peak_idx])

    rolloff_hz = 12000.0
    for idx in range(peak_idx, len(freqs)):
        if freqs[idx] > 12000.0:
            break
        if rel_env_db[idx] <= peak_db - 12.0:
            rolloff_hz = float(freqs[idx])
            break

    slope_mask = (freqs >= 3000.0) & (freqs <= 8000.0)
    slope_octaves = np.log2(freqs[slope_mask] / 3000.0)
    slope_db_per_oct = float(np.polyfit(slope_octaves, rel_env_db[slope_mask], 1)[0])

    # 7. Tonal texture scores (mud, bite, fizz, mid scoop)
    mud_db = _band_mean_db(freqs, rel_env_db, 200.0, 450.0)
    bite_db = _band_mean_db(freqs, rel_env_db, 2000.0, 4500.0)
    fizz_db = _band_mean_db(freqs, rel_env_db, 5500.0, 10000.0)

    mud_score = float(np.clip((mud_db - (-3.0)) / 12.0, 0.0, 1.0))
    bite_score = float(np.clip((bite_db - (-12.0)) / 16.0, 0.0, 1.0))
    fizz_score = float(np.clip((fizz_db - (-24.0)) / 20.0, 0.0, 1.0))
    mid_scoop_db = round(
        eq_bands_db["mid"] - 0.5 * (eq_bands_db["bass"] + eq_bands_db["high_mid"]),
        2,
    )

    return {
        "eq_bands_db": eq_bands_db,
        "third_octave_db": third_octave_db,
        "cab_rolloff_hz": round(rolloff_hz, 1),
        "cab_rolloff_slope_db_per_oct": round(slope_db_per_oct, 2),
        "mid_scoop_db": mid_scoop_db,
        "mud_score": round(mud_score, 3),
        "bite_score": round(bite_score, 3),
        "fizz_score": round(fizz_score, 3),
    }