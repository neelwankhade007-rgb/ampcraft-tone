from __future__ import annotations

from pathlib import Path
import librosa
import numpy as np
from scipy.signal import welch

from tone_engine.dsp.audio_io import find_loudest_window, load_guitar_channels
from tone_engine.dsp.distortion import analyze_distortion
from tone_engine.dsp.effects import analyze_effects
from tone_engine.dsp.spectral import analyze_spectrum
from tone_engine.schemas.audio import (
    AcousticProfile,
    DistortionProfile,
    EQBandEnergy,
    EffectsProfile,
    SpectralProfile,
)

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
    nperseg = min(4096, len(y))
    freqs, psd = welch(y, fs=sr, nperseg=nperseg)

    raw_energies: dict[str, float] = {}
    for band_name, (low_hz, high_hz) in EQ_BANDS.items():
        mask = (freqs >= low_hz) & (freqs < high_hz)
        if np.any(mask):
            raw_energies[band_name] = float(np.trapezoid(psd[mask], freqs[mask]))
        else:
            raw_energies[band_name] = 0.0

    total_energy = sum(raw_energies.values())
    if total_energy <= 1e-12:
        return {name: 0.0 for name in EQ_BANDS}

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
    brightness_score = float(np.clip((centroid - 500.0) / 4000.0, 0.0, 1.0))

    return {
        "spectral_centroid_hz": round(centroid, 2),
        "spectral_rolloff_hz": round(rolloff, 2),
        "spectral_flatness": round(flatness, 5),
        "brightness_score": round(brightness_score, 4),
    }


def analyze_signal(
    y_mono: np.ndarray,
    sr: int = 44100,
    y_stereo: np.ndarray | None = None,
) -> AcousticProfile:
    """Run pro-grade spectral, distortion, and effects analysis on preprocessed audio."""
    y_mono = np.asarray(y_mono, dtype=np.float32)

    eq_summary = compute_eq_bands(y_mono, sr=sr)
    shape_summary = compute_spectral_shape(y_mono, sr=sr)

    spec_raw = analyze_spectrum(y_mono, sr=sr)
    spectral = SpectralProfile(
        **spec_raw,
        raw_sub_bass_ratio=eq_summary["sub_bass"],
    )

    dist_raw = analyze_distortion(y_mono, sr=sr)
    distortion = DistortionProfile(**dist_raw)

    fx_raw = analyze_effects(
        y_mono,
        y_stereo=y_stereo,
        sr=sr,
        gain_score=distortion.gain_score,
    )
    effects = EffectsProfile(**fx_raw)

    return AcousticProfile(
        sample_rate=sr,
        duration_sec=round(len(y_mono) / sr, 2),
        eq_bands=EQBandEnergy(**eq_summary),
        gain_score=distortion.gain_score,
        estimated_gain_stage=distortion.estimated_gain_stage,
        brightness_score=shape_summary["brightness_score"],
        spectral=spectral,
        distortion=distortion,
        effects=effects,
    )


def analyze_audio_file(
    file_path: str | Path,
    target_sr: int = 44100,
    start_sec: float | None = None,
    end_sec: float | None = None,
    auto_window_sec: float | None = None,
) -> AcousticProfile:
    """Load, slice/window, and analyze a guitar audio file from disk."""
    loaded = load_guitar_channels(
        file_path,
        target_sr=target_sr,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    y_mono: np.ndarray = loaded["mono"]
    y_stereo: np.ndarray | None = loaded["stereo"]
    sr: int = loaded["sr"]

    analysis_window_sec: tuple[float, float] | None = None
    if auto_window_sec is not None and len(y_mono) > int(auto_window_sec * sr):
        w_start, w_end, y_mono_win = find_loudest_window(
            y_mono, sr=sr, window_sec=auto_window_sec
        )
        start_idx = int(round(w_start * sr))
        end_idx = start_idx + len(y_mono_win)
        if y_stereo is not None:
            y_stereo = y_stereo[:, start_idx:end_idx]
        y_mono = y_mono_win
        analysis_window_sec = (w_start, w_end)
    elif start_sec is not None or end_sec is not None:
        s_sec = round(float(start_sec or 0.0), 2)
        e_sec = (
            round(float(end_sec), 2)
            if end_sec is not None
            else round(s_sec + len(y_mono) / sr, 2)
        )
        analysis_window_sec = (s_sec, e_sec)

    profile = analyze_signal(y_mono, sr=sr, y_stereo=y_stereo)
    return profile.model_copy(
        update={
            "source_path": str(file_path),
            "analysis_window_sec": analysis_window_sec,
        }
    )
