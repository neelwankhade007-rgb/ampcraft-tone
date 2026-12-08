from pathlib import Path
import librosa
import numpy as np


TARGET_RMS_DB = -18.0  # Standard reference loudness (-18 dBFS)


def preprocess_signal(
    y: np.ndarray, 
    sr: int = 44100,
    trim_silence: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Clean a 1D audio array: remove dead silence and match loudness."""
    y = np.asarray(y, dtype=np.float32)

    # 1. Reject empty or completely silent audio
    if y.size == 0 or np.max(np.abs(y)) < 1e-6:
        raise ValueError("Audio signal is empty or silent.")

    # 2. Trim dead silence from the start and end
    if trim_silence:
        y, _ = librosa.effects.trim(y, top_db=35)
        if y.size == 0:
            raise ValueError("Audio signal became empty after trimming silence.")
    
    # 3. RMS-normalize so quiet and load clips have the same average energy
    if normalize:
        current_rms = float(np.sqrt(np.mean(y ** 2)))
        if current_rms > 1e-8:
            target_rms = 10.0 ** (TARGET_RMS_DB / 20.0)  # ~0.1259
            y = y * (target_rms / current_rms)
        
        # Safety check: if a sharp pick transient went above 0.99,
        # Scale the whole signal down proportionally instead of hard-clipping it
        peak = float(np.max(np.abs(y)))
        if peak > 0.99:
            y = y * (0.99 / peak)
    
    return y


def load_guitar_audio(
    file_path: str | Path,
    target_sr: int = 44100,
    trim_silence: bool = True,
    normalize: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio file from disk as mono at target_sr and preprocess it."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    
    # mono=True blends L+R into one array; sr=target resamples to 44.1 kHz
    y, sr = librosa.load(path, sr=target_sr, mono=True)
    y = preprocess_signal(y, sr=sr, trim_silence=trim_silence, normalize=normalize)
    return y, sr