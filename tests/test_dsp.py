from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tone_engine.dsp import (
    analyze_audio_file,
    analyze_signal,
    compare_profiles,
    preprocess_signal,
)
from tone_engine.dsp.features import compute_eq_bands, compute_spectral_shape
from tone_engine.schemas import AcousticProfile, ToneComparison


def _make_plucked_clean_wave(sr: int = 44100, duration_sec: float = 2.0) -> np.ndarray:
    """Synthetic dynamic plucked clean-style waveform with sharp transients and fast decay."""
    n = int(sr * duration_sec)
    t = np.linspace(0, duration_sec, n, endpoint=False)
    envelope = np.zeros(n, dtype=np.float32)
    for start_sec in (0.0, 0.5, 1.0, 1.5):
        idx = int(start_sec * sr)
        seg_len = min(int(0.45 * sr), n - idx)
        seg_t = np.arange(seg_len, dtype=np.float32) / sr
        envelope[idx : idx + seg_len] = np.exp(-12.0 * seg_t)
    carrier = (
        0.7 * np.sin(2 * np.pi * 220.0 * t)
        + 0.3 * np.sin(2 * np.pi * 440.0 * t)
    )
    return (envelope * carrier).astype(np.float32)


def _make_clipped_dirty_wave(sr: int = 44100, duration_sec: float = 2.0) -> np.ndarray:
    """Synthetic sustained hard-clipped multi-harmonic waveform."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    raw = (
        0.6 * np.sin(2 * np.pi * 110.0 * t)
        + 0.4 * np.sin(2 * np.pi * 220.0 * t)
        + 0.3 * np.sin(2 * np.pi * 330.0 * t)
        + 0.25 * np.sin(2 * np.pi * 550.0 * t)
        + 0.2 * np.sin(2 * np.pi * 880.0 * t)
    )
    clipped = np.tanh(8.0 * raw)
    return clipped.astype(np.float32)


def test_preprocess_signal_trims_normalizes_and_rejects_silent():
    sr = 44100
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    tone = 0.02 * np.sin(2 * np.pi * 440.0 * t)
    padded = np.concatenate([np.zeros(sr), tone, np.zeros(sr)])

    clean = preprocess_signal(padded, sr=sr)
    assert len(clean) < len(padded)
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(clean ** 2))))
    assert rms_db == pytest.approx(-18.0, abs=0.5)

    with pytest.raises(ValueError, match="empty or silent"):
        preprocess_signal(np.array([], dtype=np.float32), sr=sr)

    with pytest.raises(ValueError, match="empty or silent"):
        preprocess_signal(np.zeros(sr, dtype=np.float32), sr=sr)


def test_eq_bands_and_spectral_shape_distinguish_dark_vs_bright():
    sr = 44100
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    dark = (0.2 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)
    bright = (0.2 * np.sin(2 * np.pi * 2500.0 * t)).astype(np.float32)

    dark_eq = compute_eq_bands(dark, sr=sr)
    bright_eq = compute_eq_bands(bright, sr=sr)
    assert dark_eq["bass"] > 0.9
    assert bright_eq["high_mid"] > 0.9

    dark_shape = compute_spectral_shape(dark, sr=sr)
    bright_shape = compute_spectral_shape(bright, sr=sr)
    assert bright_shape["spectral_centroid_hz"] > dark_shape["spectral_centroid_hz"]
    assert bright_shape["brightness_score"] > dark_shape["brightness_score"]


def test_dynamics_and_gain_distinguish_clean_vs_clipped():
    sr = 44100
    clean = preprocess_signal(_make_plucked_clean_wave(sr=sr), sr=sr)
    dirty = preprocess_signal(_make_clipped_dirty_wave(sr=sr), sr=sr)

    clean_profile = analyze_signal(clean, sr=sr)
    dirty_profile = analyze_signal(dirty, sr=sr)

    assert isinstance(clean_profile, AcousticProfile)
    assert isinstance(dirty_profile, AcousticProfile)
    assert clean_profile.gain_score < dirty_profile.gain_score
    assert clean_profile.env_dynamic_range_db > dirty_profile.env_dynamic_range_db
    assert clean_profile.kurtosis > dirty_profile.kurtosis


def test_compare_profiles_self_and_clean_vs_dirty():
    sr = 44100
    clean = preprocess_signal(_make_plucked_clean_wave(sr=sr), sr=sr)
    dirty = preprocess_signal(_make_clipped_dirty_wave(sr=sr), sr=sr)

    clean_profile = analyze_signal(clean, sr=sr)
    dirty_profile = analyze_signal(dirty, sr=sr)

    same = compare_profiles(clean_profile, clean_profile)
    assert isinstance(same, ToneComparison)
    assert same.similarity_score == 100.0
    assert same.gain_delta == 0.0
    assert same.brightness_delta == 0.0
    assert all(v == 0.0 for v in same.band_deltas.values())

    # Also verify dict input compatibility
    same_from_dict = compare_profiles(
        clean_profile.model_dump(),
        clean_profile.model_dump(),
    )
    assert same_from_dict.similarity_score == 100.0

    diff = compare_profiles(dirty_profile, clean_profile)
    assert diff.gain_delta > 0.0
    assert len(diff.recommendations) >= 1


def test_analyze_audio_file_loads_wav_and_sets_source_path(tmp_path: Path):
    sr = 44100
    wav_path = tmp_path / "test_guitar.wav"
    wave = _make_plucked_clean_wave(sr=sr, duration_sec=1.5)
    sf.write(str(wav_path), wave, sr)

    profile = analyze_audio_file(wav_path, target_sr=sr)
    assert isinstance(profile, AcousticProfile)
    assert profile.source_path == str(wav_path)
    assert profile.sample_rate == sr
    assert profile.duration_sec > 0.0
