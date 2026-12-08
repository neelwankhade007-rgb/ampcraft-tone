
from enum import Enum


class KnowledgeDomain(str, Enum):
    SONG = "song"
    GEAR = "gear"
    TONE_ENGINEERING = "tone_engineering"
    PRODUCTION = "production"


class SourceType(str, Enum):
    OFFICIAL_MANUAL = "official_manual"
    MANUFACTURER = "manufacturer"
    ARTIST_INTERVIEW = "artist_interview"
    PRODUCER_INTERVIEW = "producer_interview"
    RECORDING_ARTICLE = "recording_article"
    RIG_RUNDOWN = "rig_rundown"
    GEAR_DATABASE = "gear_database"
    TONE_GUIDE = "tone_guide"
    FORUM = "forum"
    TUTORIAL = "tutorial"
    UNKNOWN = "unknown"


class DocumentFormat(str, Enum):
    WEB_PAGE = "web_page"
    PDF = "pdf"
    TRANSCRIPT = "transcript"
    TEXT = "text"
    SEARCH_SNIPPET = "search_snippet"
    YOUTUBE_TRANSCRIPT = "youtube_transcript"


class ClaimType(str, Enum):
    ORIGINAL_STUDIO = "original_studio"
    LIVE_RIG = "live_rig"
    ARTIST_GENERAL = "artist_general"
    RECREATION = "recreation"
    GEAR_SPECIFICATION = "gear_specification"
    ENGINEERING_PRINCIPLE = "engineering_principle"
    INFERENCE = "inference"
    UNKNOWN = "unknown"


class EvidenceStatus(str, Enum):
    UNVALIDATED = "unvalidated"
    SUPPORTED = "supported"
    VERIFIED = "verified"
    UNSUPPORTED = "unsupported"
    CONFLICTING = "conflicting"
    UNKNOWN = "unknown"


class CapabilityStatus(str, Enum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"
