from __future__ import annotations

from pydantic import BaseModel, Field

from tone_engine.schemas.audio import GainStage
from tone_engine.schemas.gear import AmpFamily, CabType, FxType


class EvidenceItem(BaseModel):
    claim: str
    source_type: str  # "rag_original" | "rag_recreation" | "dsp"
    source_ref: str = ""


class FxIntent(BaseModel):
    fx_type: FxType
    role: str
    intensity: str = "moderate"  # "subtle" | "moderate" | "heavy"
    notes: str = ""
    source: str = "rag"  # "rag" | "dsp" | "rag+dsp"


class EQIntent(BaseModel):
    bass_bias: float = 0.0
    low_mid_bias: float = 0.0
    mid_bias: float = 0.0
    high_mid_bias: float = 0.0
    treble_bias: float = 0.0
    target_eq_bands_db: dict[str, float] | None = None
    cab_brightness: str = "balanced"  # "dark" | "balanced" | "bright"


class SongToneBlueprint(BaseModel):
    song_title: str
    artist: str = ""
    section: str = "main"
    amp_families: list[AmpFamily] = Field(default_factory=list)
    cab_types: list[CabType] = Field(default_factory=list)
    pickup_hint: str = "unknown"  # "single_coil" | "humbucker" | "p90" | "unknown"
    gain_stage: GainStage = GainStage.CRUNCH
    gain_score: float = Field(default=0.5, ge=0.0, le=1.0)
    tightness_score: float = Field(default=0.5, ge=0.0, le=1.0)
    eq_intent: EQIntent = Field(default_factory=EQIntent)
    effects: list[FxIntent] = Field(default_factory=list)
    stereo_width: str = "mono"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
