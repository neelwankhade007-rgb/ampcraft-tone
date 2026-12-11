from enum import Enum

from pydantic import BaseModel, Field


class GainStage(str, Enum):
    CLEAN = "clean"
    EDGE_OF_BREAKUP = "edge_of_breakup"
    CRUNCH = "crunch"
    HIGH_GAIN = "high_gain"


class EQBandEnergy(BaseModel):
    sub_bass: float
    bass: float
    low_mid: float
    mid: float
    high_mid: float
    treble: float
    air: float


class SpectralProfile(BaseModel):
    eq_bands_db: dict[str, float]
    third_octave_db: dict[str, float]
    cab_rolloff_hz: float
    cab_rolloff_slope_db_per_oct: float
    mid_scoop_db: float
    mud_score: float
    bite_score: float
    fizz_score: float
    raw_sub_bass_ratio: float


class DistortionProfile(BaseModel):
    rms_db: float
    crest_factor_db: float
    env_dynamic_range_db: float
    kurtosis: float
    spectral_bandwidth_hz: float
    gain_score: float
    estimated_gain_stage: GainStage
    percussive_ratio: float
    attack_sharpness: float
    tightness_score: float
    attack_feel: str
    even_harmonic_ratio: float
    clipping_character: str


class EffectsProfile(BaseModel):
    is_stereo: bool
    stereo_correlation: float
    side_ratio: float
    stereo_width_score: float
    stereo_feel: str
    reverb_score: float
    decay_drop_250ms_db: float
    stereo_tail_bloom: float
    space_feel: str
    delay_detected: bool
    delay_time_ms: float | None = None
    delay_confidence: float
    modulation_type: str
    modulation_rate_hz: float
    modulation_score: float


class AcousticProfile(BaseModel):
    source_path: str = ""
    sample_rate: int
    duration_sec: float
    analysis_window_sec: tuple[float, float] | None = None
    eq_bands: EQBandEnergy
    gain_score: float
    estimated_gain_stage: GainStage
    brightness_score: float
    spectral: SpectralProfile
    distortion: DistortionProfile
    effects: EffectsProfile


class ToneComparison(BaseModel):
    similarity_score: float
    eq_rmse_db: float
    band_deltas_db: dict[str, float]
    gain_delta: float
    tightness_delta: float
    reverb_delta: float
    stereo_width_delta: float
    cab_rolloff_delta_hz: float
    recommendations: list[str] = Field(default_factory=list)
