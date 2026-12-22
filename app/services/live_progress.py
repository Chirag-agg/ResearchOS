"""Turns a session's telemetry events into the progress shown by the live research monitor."""
import json
import re
from typing import Optional, Set
from uuid import UUID

from app.models.telemetry import TelemetryEvent, TelemetryEventType, TelemetryStage

_ROUND_RE = re.compile(r"Round (\d+)/(\d+) started")
_PAGE_RE = re.compile(r"Page (\d+)/(\d+)")
_CHUNK_RE = re.compile(r"Chunk (\d+)/(\d+)")

# How far through a round each stage begins, in percent
_STAGE_START = {
    TelemetryStage.QUERY_GENERATION: 10.0,
    TelemetryStage.SEARCH: 20.0,
    TelemetryStage.FETCH: 20.0,
    TelemetryStage.CLAIM_EXTRACTION: 50.0,
    TelemetryStage.VALIDATION: 80.0,
    TelemetryStage.PAGE_ANALYSIS: 85.0,
    TelemetryStage.KNOWLEDGE_BUILDING: 90.0,
    TelemetryStage.GAP_DISCOVERY: 93.0,
    TelemetryStage.PLANNING: 95.0,
}
_REPORT_PERCENT = 98.0
# Share of the bar filled when the last round ends; the rest is for writing the answer
_ROUNDS_PERCENT = 95.0


def _metadata(event: TelemetryEvent) -> dict:
    try:
        data = json.loads(event.metadata_json) if event.metadata_json else {}
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _stage_of(event: TelemetryEvent) -> TelemetryStage:
    """Every URL event is recorded under FETCH; map each to the stage it really belongs to."""
    name = TelemetryEventType(event.event_type).name
    if name.startswith("URL_ANALYSIS"):
        return TelemetryStage.PAGE_ANALYSIS
    if name.startswith("RESEARCH_PLAN"):
        return TelemetryStage.QUERY_GENERATION
    if name.startswith("PIPELINE"):
        return TelemetryStage.SEARCH
    return event.stage


class LiveProgress:
    """
    Accumulates events in order. The polling endpoint replays every stored event through it, and
    the event stream feeds it live, so both always report the same numbers.
    """

    def __init__(self):
        self.stage = TelemetryStage.SESSION
        self.state = "running"
        self.percent = 0.0
        self.pages_total = 0
        self.pages_completed = 0
        self.validated_claims = 0
        self.current_round: Optional[int] = None
        self.total_rounds: Optional[int] = None
        self.current_url: Optional[str] = None
        self.current_chunk: Optional[int] = None
        self.total_chunks: Optional[int] = None
        self._claims = 0
        # Claims found on the pages finished so far this round, before duplicates are removed
        self._claims_in_progress = 0
        self._extraction_page = 0
        self._extraction_pages = 0
        self._seen: Set[UUID] = set()

    @property
    def claims_extracted(self) -> int:
        return self._claims + self._claims_in_progress

    def apply(self, event: TelemetryEvent) -> None:
        if event.id in self._seen:
            return
        self._seen.add(event.id)

        kind, message, meta = TelemetryEventType(event.event_type), event.message or "", _metadata(event)
        stage = _stage_of(event)

        if event.url and event.url.startswith("http"):
            self.current_url = event.url

        if kind == TelemetryEventType.URL_QUEUED:
            self.pages_total += 1
        elif kind == TelemetryEventType.URL_FETCH_COMPLETED:
            if meta.get("fetch_status", "success") == "success":
                self.pages_completed += 1
        elif kind in (TelemetryEventType.CHUNK_PROCESSING_STARTED, TelemetryEventType.CHUNK_PROCESSING_COMPLETED):
            if kind == TelemetryEventType.CHUNK_PROCESSING_COMPLETED:
                self._claims += meta.get("claims_extracted", 0)
            match = _CHUNK_RE.search(message)
            if match:
                self.current_chunk, self.total_chunks = int(match.group(1)), int(match.group(2))
        elif kind == TelemetryEventType.PROGRESS:
            if stage == TelemetryStage.VALIDATION:
                self.validated_claims += 1
            elif stage == TelemetryStage.CLAIM_EXTRACTION:
                self._claims_in_progress += meta.get("claims_found", 0)
                match = _PAGE_RE.search(message)
                if match:
                    self._extraction_page, self._extraction_pages = int(match.group(1)), int(match.group(2))
            elif stage == TelemetryStage.SESSION:
                match = _ROUND_RE.search(message)
                if match:
                    self.current_round, self.total_rounds = int(match.group(1)), int(match.group(2))
                    self._extraction_page = self._extraction_pages = 0
        elif kind == TelemetryEventType.METRIC and "claims_supported" in meta:
            # Final counts for the round
            self._claims += meta.get("claims_extracted", 0)
            self._claims_in_progress = 0
            self.validated_claims += meta.get("claims_supported", 0) + meta.get("claims_weak_support", 0)

        self._advance(stage, kind)

    def _advance(self, stage: TelemetryStage, kind: TelemetryEventType) -> None:
        if stage == TelemetryStage.SESSION:
            if kind in (TelemetryEventType.COMPLETED, TelemetryEventType.FAILED):
                self.stage = stage
                self.state = "completed" if kind == TelemetryEventType.COMPLETED else "failed"
                self.percent = 100.0
            # Other session events (round markers, summaries) do not say which stage is running
            return

        self.stage = stage
        if stage == TelemetryStage.REPORT_GENERATION:
            percent = _REPORT_PERCENT
        else:
            percent = _STAGE_START.get(stage, 0.0)
            if stage == TelemetryStage.FETCH and self.pages_total:
                percent += (self.pages_completed / self.pages_total) * 30.0
            elif stage == TelemetryStage.CLAIM_EXTRACTION and self._extraction_pages:
                percent += (self._extraction_page / self._extraction_pages) * 30.0
            elif stage == TelemetryStage.VALIDATION and self.claims_extracted and not self.current_round:
                percent += min(1.0, self.validated_claims / self.claims_extracted) * 20.0
            if self.total_rounds and self.total_rounds > 1:
                done = (self.current_round or 1) - 1
                within = min(percent, _ROUNDS_PERCENT) / _ROUNDS_PERCENT
                percent = (done + within) / self.total_rounds * _ROUNDS_PERCENT
        # Never move backwards, and only the end of the session fills the bar
        if self.state == "running":
            self.percent = round(max(self.percent, min(percent, 99.0)), 1)
