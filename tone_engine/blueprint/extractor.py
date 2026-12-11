from __future__ import annotations

import json
from typing import Any

from tone_engine.config import Config
from tone_engine.schemas.audio import GainStage
from tone_engine.schemas.blueprint import (
    EQIntent,
    EvidenceItem,
    FxIntent,
    SongToneBlueprint,
)
from tone_engine.schemas.document import RetrievedChunk
from tone_engine.schemas.gear import AmpFamily, CabType, FxType

_AMP_KEYWORDS: tuple[tuple[tuple[str, ...], AmpFamily], ...] = (
    (("dual rectifier", "mesa rectifier", "mesa boogie", "mesa/boogie", "recto", "cali rectifire"), AmpFamily.MESA_RECTIFIER),
    (("jcm800", "jcm-800", "jcm 800", "jcm900", "jcm-900", "jcm2000", "jcm-2000"), AmpFamily.MARSHALL_JCM),
    (("plexi", "1959", "jtm45", "jtm-45", "marshall"), AmpFamily.MARSHALL_PLEXI),
    (("5150", "6505", "evh"), AmpFamily.PEAVEY_5150),
    (("slo-100", "slo100", "soldano"), AmpFamily.SOLDANO_SLO),
    (("twin reverb", "deluxe reverb", "princeton", "blackface", "fender"), AmpFamily.FENDER_BLACKFACE),
    (("bassman", "tweed"), AmpFamily.FENDER_TWEED),
    (("ac30", "ac15", "vox"), AmpFamily.VOX_AC),
    (("jc-120", "jc120", "jazz chorus", "roland jc"), AmpFamily.ROLAND_JC),
    (("orange", "rockerverb", "cr120"), AmpFamily.ORANGE),
    (("dumble", "overdrive special"), AmpFamily.DUMBLE),
    (("bogner", "ecstasy", "uberschall"), AmpFamily.BOGNER),
    (("diezel", "herbert", "vh4"), AmpFamily.DIEZEL),
    (("friedman", "be-100"), AmpFamily.FRIEDMAN_BE),
    (("randall", "warhead", "lynch box"), AmpFamily.RANDALL),
    (("ampeg", "svt"), AmpFamily.BASS_SVT),
    (("acoustic", "piezo"), AmpFamily.ACOUSTIC),
)

_CAB_KEYWORDS: tuple[tuple[tuple[str, ...], CabType], ...] = (
    (("v30", "vintage 30", "rectifier 4x12", "mesa 4x12"), CabType.CAB_4X12_V30),
    (("greenback", "1960a", "1960b", "bluegrill"), CabType.CAB_4X12_GREENBACK),
    (("t75", "g12t-75"), CabType.CAB_4X12_T75),
    (("4x12", "uberkab"), CabType.CAB_4X12_MODERN),
    (("2x12", "twin", "ac30"), CabType.CAB_2X12_OPEN),
    (("1x12", "deluxe"), CabType.CAB_1X12_OPEN),
    (("custom ir", "impulse response", ".wav ir"), CabType.CUSTOM_IR),
)

_FX_KEYWORDS: tuple[tuple[tuple[str, ...], FxType, str, str], ...] = (
    (("tube screamer", "tubescreamer", "ts808", "ts-808", "ts9", "t-scream"), FxType.TUBESCREAMER, "tighten_low_end", "moderate"),
    (("pro co rat", "rat distortion", "r-dist"), FxType.DISTORTION_RAT, "drive", "moderate"),
    (("ds-1", "dist one"), FxType.DISTORTION_DS1, "drive", "moderate"),
    (("sd-1", "super od", "overdrive"), FxType.OVERDRIVE, "drive", "moderate"),
    (("klon", "centaur", "cent od"), FxType.KLON_BOOST, "lead_boost", "subtle"),
    (("fuzz", "big muff", "fuzzface"), FxType.FUZZ, "drive", "heavy"),
    (("compressor", "rack comp"), FxType.COMPRESSOR, "dynamics", "moderate"),
    (("graphic eq", "studio eq", "10-band eq", "ge-7", "guitar eq"), FxType.EQ_GRAPHIC, "tone_shaping", "moderate"),
    (("doubler", "double-tracked", "double tracked", "double tracking"), FxType.DOUBLER, "stereo_width", "moderate"),
    (("chorus", "jc-120 chorus"), FxType.CHORUS, "modulation", "moderate"),
    (("phaser", "phase 90"), FxType.PHASER, "modulation", "moderate"),
    (("flanger",), FxType.FLANGER, "modulation", "moderate"),
    (("tremolo",), FxType.TREMOLO, "modulation", "moderate"),
    (("tape echo", "echoplex"), FxType.DELAY_TAPE, "ambience", "moderate"),
    (("analog delay", "analog dly"), FxType.DELAY_ANALOG, "ambience", "moderate"),
    (("delay", "echo"), FxType.DELAY_DIGITAL, "ambience", "moderate"),
    (("spring reverb", "spring rvb"), FxType.REVERB_SPRING, "ambience", "moderate"),
    (("plate reverb", "plate rvb"), FxType.REVERB_PLATE, "ambience", "moderate"),
    (("hall reverb", "hall rvb"), FxType.REVERB_HALL, "ambience", "moderate"),
    (("reverb",), FxType.REVERB_ROOM, "ambience", "moderate"),
)

_RECREATION_MARKERS = (
    "tonelib",
    "preset",
    "patch",
    "recreation",
    "cover",
    "settings for",
    "how to sound like",
    "tone_guide",
    "forum",
    "tutorial",
    "youtube.com",
)


def _classify_source_type(chunk: RetrievedChunk) -> str:
    meta = chunk.chunk.metadata
    src_type = str(meta.get("source_type", "")).lower()
    src_uri = str(meta.get("source_uri", "")).lower()
    text_lower = chunk.chunk.text.lower()
    if any(m in src_type or m in src_uri or m in text_lower for m in _RECREATION_MARKERS):
        return "rag_recreation"
    return "rag_original"


def _infer_gain_stage(combined_text: str) -> tuple[GainStage, float]:
    lower = combined_text.lower()
    if any(k in lower for k in ("high gain", "high-gain", "metal", "heavy distortion", "dual rectifier", "5150", "6505", "herbert")):
        return GainStage.HIGH_GAIN, 0.82
    if any(k in lower for k in ("crunch", "overdrive", "jcm800", "jcm-800", "plexi", "rock distortion", "rat")):
        return GainStage.CRUNCH, 0.60
    if any(k in lower for k in ("edge of breakup", "light breakup", "slightly dirty", "pushed clean")):
        return GainStage.EDGE_OF_BREAKUP, 0.38
    if any(k in lower for k in ("clean", "jazz chorus", "jc-120", "twin reverb")):
        return GainStage.CLEAN, 0.18
    return GainStage.CRUNCH, 0.50


def _infer_pickup_hint(combined_text: str) -> str:
    lower = combined_text.lower()
    if any(k in lower for k in ("single coil", "single-coil", "stratocaster", "telecaster", "strat", "tele")):
        return "single_coil"
    if any(k in lower for k in ("p90", "p-90")):
        return "p90"
    if any(k in lower for k in ("humbucker", "les paul", "prs", "emg", "active pickup")):
        return "humbucker"
    return "unknown"


def extract_blueprint_rule_based(
    song_title: str,
    chunks: list[RetrievedChunk],
    artist: str = "",
    section: str = "main",
) -> SongToneBlueprint:
    """Deterministic keyword/rule parser converting retrieved RAG chunks into a SongToneBlueprint."""
    if not chunks:
        return SongToneBlueprint(
            song_title=song_title,
            artist=artist,
            section=section,
            confidence=0.15,
        )

    amp_families: list[AmpFamily] = []
    cab_types: list[CabType] = []
    effects_by_type: dict[FxType, FxIntent] = {}
    evidence: list[EvidenceItem] = []

    combined_texts: list[str] = []

    for item in chunks:
        text = item.chunk.text
        lower = text.lower()
        combined_texts.append(text)
        source_type = _classify_source_type(item)
        source_ref = str(
            item.chunk.metadata.get("source_uri")
            or item.chunk.metadata.get("title")
            or item.chunk.chunk_id
        )

        matched_parts: list[str] = []

        for keywords, family in _AMP_KEYWORDS:
            if any(k in lower for k in keywords):
                if family not in amp_families:
                    amp_families.append(family)
                matched_parts.append(f"amp={family.value}")

        for keywords, cab in _CAB_KEYWORDS:
            if any(k in lower for k in keywords):
                if cab not in cab_types:
                    cab_types.append(cab)
                matched_parts.append(f"cab={cab.value}")

        for keywords, fx_type, role, intensity in _FX_KEYWORDS:
            if any(k in lower for k in keywords):
                if fx_type not in effects_by_type:
                    effects_by_type[fx_type] = FxIntent(
                        fx_type=fx_type,
                        role=role,
                        intensity=intensity,
                        source="rag",
                    )
                matched_parts.append(f"fx={fx_type.value}")

        if matched_parts:
            snippet = " ".join(text.split())[:160]
            evidence.append(
                EvidenceItem(
                    claim=f"{', '.join(dict.fromkeys(matched_parts))}: {snippet}",
                    source_type=source_type,
                    source_ref=source_ref,
                )
            )

    full_text = "\n".join(combined_texts)
    gain_stage, gain_score = _infer_gain_stage(full_text)
    pickup_hint = _infer_pickup_hint(full_text)

    mid_bias = -0.3 if any(k in full_text.lower() for k in ("scooped", "mid scoop")) else (
        0.3 if any(k in full_text.lower() for k in ("mid boost", "mid-forward", "mid push")) else 0.0
    )
    cab_brightness = (
        "bright" if "bright" in full_text.lower()
        else ("dark" if "dark" in full_text.lower() or "warm" in full_text.lower() else "balanced")
    )
    stereo_width = (
        "wide_stereo"
        if any(k in full_text.lower() for k in ("double-tracked", "double tracked", "stereo"))
        else "mono"
    )

    confidence = round(min(0.85, 0.30 + 0.12 * len(evidence)), 2) if evidence else 0.20

    return SongToneBlueprint(
        song_title=song_title,
        artist=artist,
        section=section,
        amp_families=amp_families,
        cab_types=cab_types,
        pickup_hint=pickup_hint,
        gain_stage=gain_stage,
        gain_score=gain_score,
        tightness_score=0.65 if FxType.TUBESCREAMER in effects_by_type else 0.50,
        eq_intent=EQIntent(mid_bias=mid_bias, cab_brightness=cab_brightness),
        effects=list(effects_by_type.values()),
        stereo_width=stereo_width,
        confidence=confidence,
        evidence=evidence,
    )


_BLUEPRINT_SYSTEM_PROMPT = """You are a guitar tone architect for AmpCraft-Tone.
Extract a structured SongToneBlueprint JSON from the provided RAG chunks (original rig info and community recreations).
Use ONLY facts supported by the provided chunks and strictly follow the SongToneBlueprint JSON schema enum values.
Distinguish original artist gear ("rag_original") from community recreation guides ("rag_recreation") in evidence."""


class BlueprintExtractor:
    def __init__(
        self,
        groq_client: Any = None,
        model: str | None = None,
        temperature: float = 0.0,
    ):
        self._client = groq_client
        self.model = model or Config.GROQ_MODEL
        self.temperature = temperature

    def _get_client(self) -> Any:
        if self._client is None:
            if not Config.GROQ_API_KEY:
                raise ValueError("GROQ_API_KEY is missing from .env")
            from groq import Groq

            self._client = Groq(api_key=Config.GROQ_API_KEY)
        return self._client

    def extract(
        self,
        song_title: str,
        chunks: list[RetrievedChunk],
        artist: str = "",
        section: str = "main",
        use_llm: bool = True,
    ) -> SongToneBlueprint:
        if not chunks:
            return extract_blueprint_rule_based(
                song_title, chunks, artist=artist, section=section
            )

        if not use_llm or (self._client is None and not Config.GROQ_API_KEY):
            return extract_blueprint_rule_based(
                song_title, chunks, artist=artist, section=section
            )

        chunks_text = "\n---\n".join(
            f"source_uri: {c.chunk.metadata.get('source_uri')}\n"
            f"source_type: {c.chunk.metadata.get('source_type')}\n"
            f"text: {c.chunk.text}"
            for c in chunks
        )
        messages = [
            {"role": "system", "content": _BLUEPRINT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Song: {song_title}\nArtist: {artist}\nSection: {section}\n\n"
                    f"Evidence Chunks:\n{chunks_text}"
                ),
            },
        ]

        try:
            client = self._get_client()
            schema_fmt = {
                "type": "json_schema",
                "json_schema": {
                    "name": "song_tone_blueprint",
                    "schema": SongToneBlueprint.model_json_schema(),
                },
            }
            try:
                resp = client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=messages,
                    response_format=schema_fmt,
                )
            except Exception:
                resp = client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    messages=messages,
                    response_format={"type": "json_object"},
                )
            raw = resp.choices[0].message.content or "{}"
            return SongToneBlueprint.model_validate(json.loads(raw))
        except Exception:
            return extract_blueprint_rule_based(
                song_title, chunks, artist=artist, section=section
            )
