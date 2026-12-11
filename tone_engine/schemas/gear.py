from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class AmpFamily(str, Enum):
    FENDER_BLACKFACE = "fender_blackface"
    FENDER_TWEED = "fender_tweed"
    ROLAND_JC = "roland_jc"
    VOX_AC = "vox_ac"
    MARSHALL_PLEXI = "marshall_plexi"
    MARSHALL_JCM = "marshall_jcm"
    ORANGE = "orange"
    DUMBLE = "dumble"
    MESA_RECTIFIER = "mesa_rectifier"
    SOLDANO_SLO = "soldano_slo"
    BOGNER = "bogner"
    DIEZEL = "diezel"
    RANDALL = "randall"
    PEAVEY_5150 = "peavey_5150"
    FRIEDMAN_BE = "friedman_be"
    ACOUSTIC = "acoustic"
    BASS_SVT = "bass_svt"


class CabType(str, Enum):
    CAB_1X8_TWEED = "1x8_tweed"
    CAB_1X12_OPEN = "1x12_open"
    CAB_1X12_CLOSED = "1x12_closed"
    CAB_2X10_OPEN = "2x10_open"
    CAB_2X12_OPEN = "2x12_open"
    CAB_2X12_V30 = "2x12_v30"
    CAB_2X15_OPEN = "2x15_open"
    CAB_4X10_TWEED = "4x10_tweed"
    CAB_4X12_GREENBACK = "4x12_greenback"
    CAB_4X12_V30 = "4x12_v30"
    CAB_4X12_T75 = "4x12_t75"
    CAB_4X12_MODERN = "4x12_modern"
    BASS_CAB = "bass_cab"
    CUSTOM_IR = "custom_ir"
    DIRECT = "direct"


class FxType(str, Enum):
    # Dynamics / Utility
    SPLITTER = "splitter"
    NOISE_GATE = "noise_gate"
    BOOSTER = "booster"
    VOLUME = "volume"
    EQ_GRAPHIC = "eq_graphic"
    DOUBLER = "doubler"
    COMPRESSOR = "compressor"
    ACOUSTIC_SIM = "acoustic_sim"
    WAH = "wah"
    AUTO_WAH = "auto_wah"
    PICKUP_SIM = "pickup_sim"

    # Drive
    TUBESCREAMER = "tubescreamer"
    OVERDRIVE = "overdrive"
    KLON_BOOST = "klon_boost"
    TREBLE_BOOST = "treble_boost"
    DISTORTION_DS1 = "distortion_ds1"
    DISTORTION_RAT = "distortion_rat"
    DISTORTION_METAL = "distortion_metal"
    FUZZ = "fuzz"
    OCTAVE_FUZZ = "octave_fuzz"
    BASS_DRIVE = "bass_drive"
    TUBE_WARMTH = "tube_warmth"

    # Modulation / SFX
    CHORUS = "chorus"
    VIBE = "vibe"
    PHASER = "phaser"
    FLANGER = "flanger"
    TREMOLO = "tremolo"
    ROTARY = "rotary"
    RING_MOD = "ring_mod"
    OCTAVE = "octave"
    PITCH_SHIFT = "pitch_shift"
    FILTER_FX = "filter_fx"
    TALK_BOX = "talk_box"
    VIBRATO_DELAY = "vibrato_delay"

    # Delay
    DELAY_ANALOG = "delay_analog"
    DELAY_TAPE = "delay_tape"
    DELAY_DIGITAL = "delay_digital"
    DELAY_MODULATED = "delay_modulated"
    DELAY_STEREO = "delay_stereo"
    DELAY_REVERSE = "delay_reverse"
    DELAY_RHYTHMIC = "delay_rhythmic"
    DELAY_HOLD = "delay_hold"

    # Reverb
    REVERB_SPRING = "reverb_spring"
    REVERB_ROOM = "reverb_room"
    REVERB_CHAMBER = "reverb_chamber"
    REVERB_PLATE = "reverb_plate"
    REVERB_HALL = "reverb_hall"
    REVERB_GATED = "reverb_gated"
    REVERB_SPECIAL = "reverb_special"


class KnobSpec(BaseModel):
    name: str
    min_val: float = 0.0
    max_val: float = 10.0
    default_val: float = 5.0
    unit: str = ""


class AmpModelSpec(BaseModel):
    id: str
    display_name: str
    based_on: str
    family: AmpFamily
    gain_range: tuple[float, float]
    default_eq_character: str
    knobs: list[KnobSpec] = Field(default_factory=list)
    notes: str = ""


class CabIRSpec(BaseModel):
    id: str
    display_name: str
    module: str = ""
    cab_type: CabType
    brightness: str
    is_user_slot: bool = False
    notes: str = ""


class FxModelSpec(BaseModel):
    id: str
    display_name: str
    based_on: str
    slot: str
    fx_type: FxType
    knobs: list[KnobSpec] = Field(default_factory=list)
    notes: str = ""


class HardwareQuirk(BaseModel):
    code: str
    description: str
    adjustment_hint: str


class OutputMonitoring(str, Enum):
    UNKNOWN = "unknown"
    IEM_HEADPHONES = "iem_headphones"
    STUDIO_MONITORS = "studio_monitors"
    DESKTOP_SPEAKERS = "desktop_speakers"
    GUITAR_AMP = "guitar_amp"


class UserRigProfile(BaseModel):
    guitar_name: str = ""
    pickup_type: str = "unknown"  # "humbucker" | "single_coil" | "p90" | "unknown"
    output_monitoring: OutputMonitoring = OutputMonitoring.UNKNOWN
    allow_pickup_sim: bool = False


class DeviceProfile(BaseModel):
    device_id: str
    display_name: str
    category: str
    chain_mode: str
    signal_chain_slots: list[str] = Field(default_factory=list)
    supports_custom_ir: bool = False
    amps: list[AmpModelSpec] = Field(default_factory=list)
    cabs: list[CabIRSpec] = Field(default_factory=list)
    effects: list[FxModelSpec] = Field(default_factory=list)
    quirks: list[HardwareQuirk] = Field(default_factory=list)
