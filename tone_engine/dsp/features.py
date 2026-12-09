from pathlib import Path
import librosa
import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis

from tone_engine.dsp.audio_io import load_guitar_audio
from tone_engine.schemas.audio import AcousticProfile, EQBandEnergy
from pathlib import Path
from tone_engine.dsp.audio_io import load_guitar_audio
from scipy.stats import kurtosis


# Guitar-focused frequency bands (Hz)
EQ_BANDS: dict[str, tuple[float, float]] = {
    "sub_bass": (20.0, 80.0),
    "bass": (80.0, 250.0),
    "low_mid": (250.0, 600.0),
    "mid": (600.0, 1600.0),
    "high_mid": (1600.0, 4000.0),
    "treble": (4000.0, 8000.0),
    "air": (8000.0, 14000.0),
}


def compute_eq_bands(y: np.ndarray, sr: int = 44100) -> dict[str, float]:
    """Compute normalized energy share (0.0 to 1.0) across 7 guitar EQ bands."""
    # nperseg=4096 gives ~10.8 Hz frequency resolution at 44.1 kHz
    nperseg = min(4096, len(y))
    freqs, psd = welch(y, fs=sr, nperseg=nperseg)

    raw_energies: dict[str, float] = {}
    for band_name, (low_hz, high_hz) in EQ_BANDS.items():
        # Create a True/False mask for frequencies inside this band
        mask = (freqs >= low_hz) & (freqs < high_hz)
        # Integrate (area under the curve) the power inside this band
        if np.any(mask):
            raw_energies[band_name] = float(np.trapezoid(psd[mask], freqs[mask]))
        else:
            raw_energies[band_name] = 0.0

    total_energy = sum(raw_energies.values())
    if total_energy <= 1e-12:
        return {name: 0.0 for name in EQ_BANDS}

    # Normalize so all 7 bands sum to 1.0
    return {
        name: round(energy / total_energy, 4)
        for name, energy in raw_energies.items()
    }


def compute_spectral_shape(y: np.ndarray, sr: int = 44100) -> dict[str, float]:
    """Measure overall brightness, cab rolloff, and mid-scoop character."""
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    rolloff = float(
        np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85))
    )
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))

    # Normalize brightness to a 0.0 - 1.0 scale (typical guitar centroid sits ~500 - 4500 Hz)
    brightness_score = float(np.clip((centroid - 500.0) / 4000.0, 0.0, 1.0))

    return {
        "spectral_centroid_hz": round(centroid, 2),
        "spectral_rolloff_hz": round(rolloff, 2),
        "spectral_flatness": round(flatness, 5),
        "brightness_score": round(brightness_score, 4),
    }


def compute_dynamics_and_gain(
    y: np.ndarray,
    eq_bands: dict[str, float],
    sr: int = 44100,
) -> dict[str, float | str]:
    """Estimate compression and gain stage using cab-proof dynamics & harmonics."""
    rms = float(np.sqrt(np.mean(y ** 2)))
    rms_db = float(20.0 * np.log10(max(rms, 1e-8)))

    peak = float(np.max(np.abs(y)))
    crest_factor_db = float(20.0 * np.log10(max(peak, 1e-8) / max(rms, 1e-8)))

    # 1. Envelope dynamic range (loudness fluctuation over time)
    # Clean guitar decays fast (~12-20 dB); distorted guitar stays pinned (~2-5 dB)
    frame_rms = librosa.feature.rms(y=y)[0]
    frame_rms_db = 20.0 * np.log10(frame_rms + 1e-8)
    env_dyn_db = float(
        np.percentile(frame_rms_db, 95) - np.percentile(frame_rms_db, 25)
    )
    env_score = float(np.clip((16.0 - env_dyn_db) / 13.0, 0.0, 1.0))

    # 2. Kurtosis (waveform spikiness vs. dense clipped wall)
    # Clean transients > 2.5 -> 0.0; dense distortion <= 0.0 -> 1.0
    signal_kurtosis = float(kurtosis(y))
    kurtosis_score = float(np.clip((3.0 - signal_kurtosis) / 3.0, 0.0, 1.0))

    # 3. Spectral bandwidth (harmonic spread created by clipping)
    bandwidth_hz = float(
        np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    )
    bandwidth_score = float(np.clip((bandwidth_hz - 1400.0) / 1600.0, 0.0, 1.0))

    # Blend: 45% envelope sustain + 35% waveform density + 20% harmonic spread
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

    return {
        "rms_db": round(rms_db, 2),
        "crest_factor_db": round(crest_factor_db, 2),
        "env_dynamic_range_db": round(env_dyn_db, 2),
        "kurtosis": round(signal_kurtosis, 2),
        "spectral_bandwidth_hz": round(bandwidth_hz, 1),
        "gain_score": round(gain_score, 4),
        "estimated_gain_stage": gain_stage,
    }


def compute_mid_scoop(eq_bands: dict[str, float]) -> float:
    """Return -1.0 (heavily scooped) to +1.0 (mid-pushed)."""
    mid = eq_bands.get("mid", 0.0)
    sides = (eq_bands.get("bass", 0.0) + eq_bands.get("high_mid", 0.0)) / 2.0
    return round(float(np.clip((mid - sides) * 2.0, -1.0, 1.0)), 4)


def analyze_signal(y: np.ndarray, sr: int = 44100) -> AcousticProfile:
    """Run the full acoustic tone analysis on a preprocessed guitar array."""
    eq_bands = compute_eq_bands(y, sr=sr)
    shape = compute_spectral_shape(y, sr=sr)
    dynamics = compute_dynamics_and_gain(y, eq_bands=eq_bands, sr=sr)
    mid_scoop = compute_mid_scoop(eq_bands)

    return AcousticProfile(
        sample_rate=sr,
        duration_sec=round(len(y) / sr, 2),
        eq_bands=EQBandEnergy(**eq_bands),
        **shape,
        **dynamics,
        mid_scoop_score=mid_scoop,
    )


def analyze_audio_file(file_path: str | Path, target_sr: int = 44100) -> AcousticProfile:
    """Load, preprocess, and analyze a guitar audio file from disk."""
    y, sr = load_guitar_audio(file_path, target_sr=target_sr)
    result = analyze_signal(y, sr=sr)
    return result.model_copy(update={"source_path": str(file_path)})