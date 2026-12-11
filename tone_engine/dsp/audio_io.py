from pathlib import Path
import librosa
import numpy as np


TARGET_RMS_DB = -18.0  # Standard reference loudness (-18 dBFS)


def _compute_norm_scale(y_ref: np.ndarray, peak_ref: np.ndarray | None = None) -> float:
    """Compute a single loudness multiplier to hit TARGET_RMS_DB without clipping."""
    current_rms = float(np.sqrt(np.mean(y_ref ** 2)))
    if current_rms <= 1e-8:
        return 1.0

    target_rms = 10.0 ** (TARGET_RMS_DB / 20.0)
    scale = target_rms / current_rms

    # Check peaks on the loudest reference (stereo or mono) so nothing clips above 0.99
    ref_for_peak = y_ref if peak_ref is None else peak_ref
    peak = float(np.max(np.abs(ref_for_peak))) * scale
    if peak > 0.99:
        scale *= 0.99 / peak

    return scale


def preprocess_signal(
    y: np.ndarray,
    sr: int = 44100,
    trim_silence: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Clean a 1D mono audio array: remove dead silence and match loudness."""
    y = np.asarray(y, dtype=np.float32)

    if y.size == 0 or np.max(np.abs(y)) < 1e-6:
        raise ValueError("Audio signal is empty or silent.")

    if trim_silence:
        y, _ = librosa.effects.trim(y, top_db=35)
        if y.size == 0:
            raise ValueError("Audio signal became empty after trimming silence.")

    if normalize:
        scale = _compute_norm_scale(y)
        y = y * scale

    return y


def load_guitar_channels(
    file_path: str | Path,
    target_sr: int = 44100,
    start_sec: float | None = None,
    end_sec: float | None = None,
    trim_silence: bool = True,
    normalize: bool = True,
) -> dict:
    """Load an audio file preserving stereo (if present) plus a matched mono mix."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    offset = float(start_sec) if start_sec is not None else 0.0
    if offset < 0.0:
        raise ValueError("start_sec cannot be negative.")

    duration: float | None = None
    if end_sec is not None:
        if end_sec <= offset:
            raise ValueError("end_sec must be greater than start_sec.")
        duration = float(end_sec) - offset

    # mono=False keeps (2, N) for stereo files and (N,) for mono files
    y_raw, sr = librosa.load(
        path,
        sr=target_sr,
        mono=False,
        offset=offset,
        duration=duration,
    )
    y_raw = np.asarray(y_raw, dtype=np.float32)

    if y_raw.size == 0 or np.max(np.abs(y_raw)) < 1e-6:
        raise ValueError("Audio signal is empty or silent.")

    # Separate stereo (2, N) vs mono (N,)
    if y_raw.ndim == 2 and y_raw.shape[0] >= 2:
        y_stereo = y_raw[:2]
        y_mono = np.mean(y_stereo, axis=0)
        is_stereo = True
    else:
        y_mono = y_raw.reshape(-1)
        y_stereo = None
        is_stereo = False

    # Trim dead silence using mono, then apply the exact same cut to stereo
    if trim_silence:
        y_mono, (start_idx, end_idx) = librosa.effects.trim(y_mono, top_db=35)
        if y_mono.size == 0:
            raise ValueError("Audio signal became empty after trimming silence.")
        if y_stereo is not None:
            y_stereo = y_stereo[:, start_idx:end_idx]

    # Apply the exact same gain scale to mono and both stereo channels
    if normalize:
        scale = _compute_norm_scale(y_mono, peak_ref=y_stereo if is_stereo else y_mono)
        y_mono = y_mono * scale
        if y_stereo is not None:
            y_stereo = y_stereo * scale

    return {
        "mono": y_mono,
        "stereo": y_stereo,
        "sr": sr,
        "is_stereo": is_stereo,
        "duration_sec": round(len(y_mono) / sr, 2),
        "source_path": str(path),
    }


def load_guitar_audio(
    file_path: str | Path,
    target_sr: int = 44100,
    start_sec: float | None = None,
    end_sec: float | None = None,
    trim_silence: bool = True,
    normalize: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio file as mono at target_sr (with optional time slicing)."""
    loaded = load_guitar_channels(
        file_path,
        target_sr=target_sr,
        start_sec=start_sec,
        end_sec=end_sec,
        trim_silence=trim_silence,
        normalize=normalize,
    )
    return loaded["mono"], loaded["sr"]


def find_loudest_window(
    y: np.ndarray,
    sr: int = 44100,
    window_sec: float = 10.0,
) -> tuple[float, float, np.ndarray]:
    """Find the loudest active window of length window_sec in a 1D signal."""
    win_samples = int(window_sec * sr)
    if len(y) <= win_samples:
        return 0.0, round(len(y) / sr, 2), y

    hop = sr  # Slide in 1-second steps
    best_rms = -1.0
    best_start = 0

    for start in range(0, len(y) - win_samples + 1, hop):
        chunk = y[start : start + win_samples]
        chunk_rms = float(np.sqrt(np.mean(chunk ** 2)))
        if chunk_rms > best_rms:
            best_rms = chunk_rms
            best_start = start

    end = best_start + win_samples
    return round(best_start / sr, 2), round(end / sr, 2), y[best_start:end]