from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tone_engine.dsp import (
    analyze_audio_file,
    analyze_signal,
    compare_profiles,
    explain_profile,
    format_explanation,
    preprocess_signal,
)
from tone_engine.dsp.features import compute_eq_bands, compute_spectral_shape
from tone_engine.schemas import (
    AcousticProfile,
    DistortionProfile,
    EffectsProfile,
    SpectralProfile,
    ToneComparison,
)


def _make_plucked_clean_wave(sr: int = 44100, duration_sec: float = 2.0) -> np.ndarray:
    """Synthetic dynamic plucked clean-style waveform with sharp transients and fast decay."""
    n = int(sr * duration_sec)
    t = np.linspace(0, duration_sec, n, endpoint=False)
    envelope = np.zeros(n, dtype=np.float32)
    num_plucks = max(1, int(duration_sec / 0.5))
    for i in range(num_plucks):
        idx = int(i * 0.5 * sr)
        seg_len = min(int(0.45 * sr), n - idx)
        if seg_len <= 0:
            break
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
        + 0.15 * np.sin(2 * np.pi * 1760.0 * t)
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


def test_analyze_signal_populates_pro_subprofiles_and_distinguishes_clean_vs_clipped():
    sr = 44100
    clean = preprocess_signal(_make_plucked_clean_wave(sr=sr), sr=sr)
    dirty = preprocess_signal(_make_clipped_dirty_wave(sr=sr), sr=sr)

    clean_profile = analyze_signal(clean, sr=sr)
    dirty_profile = analyze_signal(dirty, sr=sr)

    assert isinstance(clean_profile, AcousticProfile)
    assert isinstance(clean_profile.spectral, SpectralProfile)
    assert isinstance(clean_profile.distortion, DistortionProfile)
    assert isinstance(clean_profile.effects, EffectsProfile)

    assert clean_profile.gain_score == clean_profile.distortion.gain_score
    assert clean_profile.distortion.gain_score < dirty_profile.distortion.gain_score
    assert clean_profile.distortion.env_dynamic_range_db > dirty_profile.distortion.env_dynamic_range_db
    assert clean_profile.distortion.kurtosis > dirty_profile.distortion.kurtosis


def test_analyze_audio_file_stereo_slicing_and_auto_window(tmp_path: Path):
    sr = 44100
    # Create a 6-second stereo clip where seconds 2..5 are louder than 0..2 and 5..6
    left = _make_plucked_clean_wave(sr=sr, duration_sec=6.0) * 0.2
    left[2 * sr : 5 * sr] *= 4.0
    right = np.roll(left, 350)  # Slight stereo offset
    stereo = np.stack([left, right], axis=1)

    wav_path = tmp_path / "stereo_guitar.wav"
    sf.write(str(wav_path), stereo, sr)

    # 1. Explicit start/end slicing
    sliced = analyze_audio_file(wav_path, target_sr=sr, start_sec=1.0, end_sec=3.5)
    assert sliced.source_path == str(wav_path)
    assert sliced.analysis_window_sec == (1.0, 3.5)
    assert sliced.effects.is_stereo is True

    # 2. Auto loudest windowing
    windowed = analyze_audio_file(wav_path, target_sr=sr, auto_window_sec=2.5)
    assert windowed.analysis_window_sec is not None
    w_start, w_end = windowed.analysis_window_sec
    assert w_end - w_start == pytest.approx(2.5, abs=0.1)
    assert windowed.effects.is_stereo is True
    assert windowed.effects.stereo_width_score > 0.0


def test_compare_profiles_self_and_clean_vs_dirty():
    sr = 44100
    clean = preprocess_signal(_make_plucked_clean_wave(sr=sr), sr=sr)
    dirty = preprocess_signal(_make_clipped_dirty_wave(sr=sr), sr=sr)

    clean_profile = analyze_signal(clean, sr=sr)
    dirty_profile = analyze_signal(dirty, sr=sr)

    same = compare_profiles(clean_profile, clean_profile)
    assert isinstance(same, ToneComparison)
    assert same.similarity_score == 100.0
    assert same.eq_rmse_db == 0.0
    assert same.gain_delta == 0.0
    assert same.tightness_delta == 0.0
    assert same.reverb_delta == 0.0
    assert same.stereo_width_delta == 0.0
    assert same.cab_rolloff_delta_hz == 0.0
    assert all(v == 0.0 for v in same.band_deltas_db.values())

    # Dict input compatibility
    same_from_dict = compare_profiles(
        clean_profile.model_dump(),
        clean_profile.model_dump(),
    )
    assert same_from_dict.similarity_score == 100.0

    diff = compare_profiles(dirty_profile, clean_profile)
    assert diff.gain_delta > 0.0
    assert diff.eq_rmse_db >= 0.0
    assert len(diff.recommendations) >= 1


def test_explain_profile_sections_and_sanity_warnings():
    sr = 44100
    # Sub-bass heavy waveform (50 Hz) triggers full-mix warning + flat DI warning
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)
    sub_heavy = (0.4 * np.sin(2 * np.pi * 50.0 * t) + 0.05 * np.sin(2 * np.pi * 6000.0 * t)).astype(
        np.float32
    )
    profile = analyze_signal(preprocess_signal(sub_heavy, sr=sr), sr=sr)

    # Simulate an unwindowed >30s clip to verify duration warning as well
    long_profile = profile.model_copy(update={"duration_sec": 45.0, "analysis_window_sec": None})

    explanation = explain_profile(long_profile)
    assert set(explanation["reasons"].keys()) == {
        "gain_attack",
        "eq_texture",
        "cab_top",
        "space_fx",
    }
    assert any("Heavy sub-bass" in w for w in explanation["warnings"])
    assert any("Long unwindowed clip" in w for w in explanation["warnings"])
    assert any("Raw DI" in w for w in explanation["warnings"])

    formatted = format_explanation(explanation, title="Test Report")
    assert "=== Test Report ===" in formatted
    assert "Gain/Attack:" in formatted
    assert "Space/FX" in formatted
