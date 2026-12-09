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


class AcousticProfile(BaseModel):
    source_path: str = ""
    sample_rate: int
    duration_sec: float
    eq_bands: EQBandEnergy
    spectral_centroid_hz: float
    spectral_rolloff_hz: float
    spectral_flatness: float
    brightness_score: float
    rms_db: float
    crest_factor_db: float
    env_dynamic_range_db: float
    kurtosis: float
    spectral_bandwidth_hz: float
    gain_score: float
    estimated_gain_stage: GainStage
    mid_scoop_score: float


class ToneComparison(BaseModel):
    similarity_score: float
    band_deltas: dict[str, float]
    gain_delta: float
    brightness_delta: float
    recommendations: list[str] = Field(default_factory=list)
