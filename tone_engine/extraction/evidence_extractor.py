from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from tone_engine.config import Config
from tone_engine.schemas.document import RetrievedChunk
from tone_engine.schemas.enums import ClaimType, EvidenceStatus, KnowledgeDomain
from tone_engine.schemas.evidence import EvidenceClaim, EvidenceReference


class _LLMClaimItem(BaseModel):
    subject: str
    attribute: str
    value: str | int | float | bool | None
    unit: str | None = None
    domain: KnowledgeDomain = KnowledgeDomain.GEAR
    claim_type: ClaimType = ClaimType.GEAR_SPECIFICATION
    chunk_id: str
    evidence_text: str = Field(min_length=1)
    notes: str | None = None


class _LLMExtractionPayload(BaseModel):
    established: bool
    summary: str = ""
    claims: list[_LLMClaimItem] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    query: str
    established: bool
    status: EvidenceStatus
    claims: list[EvidenceClaim] = Field(default_factory=list)
    summary: str = ""
    model: str | None = None


_SYSTEM_PROMPT = """You are an evidence-grounded technical extractor for AmpCraft-Tone.
Extract atomic factual claims that directly answer or relate to the user's query using ONLY the provided evidence chunks.

Strict rules:
1. Every claim MUST cite an exact `chunk_id` from the provided chunks and include a short verbatim quote/span from that chunk in `evidence_text`.
2. Do NOT use outside knowledge, assumptions, or guesses.
3. If the provided chunks do not contain the answer, return `"established": false`, `"claims": []`, and a brief `"summary"` explaining that the evidence does not establish the answer.
4. Respond ONLY with a valid JSON object matching this schema:
{
  "established": boolean,
  "summary": string,
  "claims": [
    {
      "subject": string,
      "attribute": string,
      "value": string | number | boolean | null,
      "unit": string | null,
      "domain": "song" | "gear" | "tone_engineering" | "production",
      "claim_type": "original_studio" | "live_rig" | "artist_general" | "recreation" | "gear_specification" | "engineering_principle" | "inference" | "unknown",
      "chunk_id": string,
      "evidence_text": string,
      "notes": string | null
    }
  ]
}"""


def _format_chunks_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = [f"Query: {query}", "", "Evidence Chunks:"]
    for item in chunks:
        chunk = item.chunk
        table_id = chunk.metadata.get("table_id")
        source_uri = chunk.metadata.get("source_uri")
        blocks.append(
            f"---\n"
            f"chunk_id: {chunk.chunk_id}\n"
            f"page_number: {chunk.page_number}\n"
            f"table_id: {table_id}\n"
            f"source_uri: {source_uri}\n"
            f"text:\n{chunk.text}"
        )
    return "\n".join(blocks)


class EvidenceExtractor:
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

    def _call_groq(self, messages: list[dict[str, str]]) -> str:
        client = self._get_client()
        schema_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "extraction_result",
                "schema": _LLMExtractionPayload.model_json_schema(),
            },
        }
        try:
            response = client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=messages,
                response_format=schema_format,
            )
        except Exception:
            response = client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=messages,
                response_format={"type": "json_object"},
            )
        return response.choices[0].message.content or "{}"

    def extract(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> ExtractionResult:
        if not chunks:
            return ExtractionResult(
                query=query,
                established=False,
                status=EvidenceStatus.UNSUPPORTED,
                claims=[],
                summary="No evidence chunks provided.",
                model=self.model,
            )

        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _format_chunks_prompt(query, chunks)},
        ]

        raw_json = self._call_groq(messages)
        payload = _LLMExtractionPayload.model_validate(json.loads(raw_json))

        chunk_map = {c.chunk.chunk_id: c for c in chunks}
        verified_claims: list[EvidenceClaim] = []

        for item in payload.claims:
            matched = chunk_map.get(item.chunk_id)
            if matched is None:
                continue

            evidence_text = item.evidence_text.strip()
            if not evidence_text:
                continue

            chunk = matched.chunk
            ref = EvidenceReference(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                evidence_text=evidence_text,
            )
            context = {
                "page_number": chunk.page_number,
                "table_id": chunk.metadata.get("table_id"),
                "source_uri": chunk.metadata.get("source_uri"),
            }
            verified_claims.append(
                EvidenceClaim(
                    domain=item.domain,
                    claim_type=item.claim_type,
                    subject=item.subject,
                    attribute=item.attribute,
                    value=item.value,
                    unit=item.unit,
                    references=[ref],
                    status=EvidenceStatus.SUPPORTED,
                    context=context,
                    notes=item.notes,
                )
            )

        established = bool(verified_claims) and payload.established
        status = (
            EvidenceStatus.SUPPORTED if established else EvidenceStatus.UNSUPPORTED
        )

        return ExtractionResult(
            query=query,
            established=established,
            status=status,
            claims=verified_claims,
            summary=payload.summary,
            model=self.model,
        )
