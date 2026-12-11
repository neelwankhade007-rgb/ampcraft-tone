from __future__ import annotations

from pydantic import BaseModel, Field

from tone_engine.schemas.blueprint import EvidenceItem


class KnobSetting(BaseModel):
    name: str
    value: float
    min_val: float
    max_val: float
    unit: str = ""
    reason: str
    source: str  # "rag" | "dsp" | "rag+dsp" | "device_default" | "quirk"


class BlockPreset(BaseModel):
    slot: str
    module: str = ""
    model_id: str
    display_name: str
    based_on: str = ""
    enabled: bool = True
    is_substitution: bool = False
    selection_reason: str
    knobs: list[KnobSetting] = Field(default_factory=list)


class TranslatedPreset(BaseModel):
    song_title: str
    artist: str = ""
    section: str = "main"
    device_id: str
    device_name: str
    signal_chain: list[BlockPreset] = Field(default_factory=list)
    rig_notes: list[str] = Field(default_factory=list)
    quirk_notes: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    evidence: list[EvidenceItem] = Field(default_factory=list)
