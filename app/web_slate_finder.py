from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from openai import OpenAI

from app.config import get_settings
from app.league_config import resolve_leagues
from app.schemas import WebMatchCandidate, WebSlate
from app.source_logger import extract_source_summaries, merge_source_summaries


class WebSlateError(RuntimeError):
    pass


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


FINISHED_TERMS = ("full-time", "full time", "final", "recap", "result", "match report", "shown as ft")
SCORELINE_PATTERN = re.compile(r"\b\d{1,2}\s*-\s*\d{1,2}\b")
FT_PATTERN = re.compile(r"\bft\b")
UPCOMING_TERMS = ("upcoming", "scheduled for", "not started", "kickoff", "kick-off", "starts")
EUROPEAN_MARKERS = (
    "England",
    "Spain",
    "Italy",
    "Germany",
    "France",
    "Netherlands",
    "Portugal",
    "Belgium",
    "Scotland",
    "Turkey",
    "Greece",
    "Austria",
    "Denmark",
    "Switzerland",
    "UEFA",
    "Premier League",
    "La Liga",
    "Serie A",
    "Bundesliga",
    "Ligue 1",
    "Eredivisie",
    "Primeira Liga",
)
TIMEZONE_MARKERS = (
    "utc",
    "gmt",
    "bst",
    "cet",
    "cest",
    "wet",
    "west",
    "et",
    "est",
    "edt",
    "ct",
    "cst",
    "cdt",
    "pt",
    "pst",
    "pdt",
    "aest",
    "aedt",
    "jst",
    "kst",
    "brt",
    "art",
)


def _cache_key(
    slate_date: str,
    leagues: list[str],
    max_matches: int,
    future_only: bool,
    include_finished: bool,
    allow_unknown_kickoff: bool,
) -> str:
    joined = "-".join(league.lower().replace(" ", "-") for league in leagues)
    mode = "future" if future_only and not include_finished else "all"
    unknown = "allow-unknown" if allow_unknown_kickoff else "known-only"
    return f"web-slate-{slate_date}-{joined[:80]}-{max_matches}-{mode}-{unknown}.json"


def slate_cache_path(
    slate_date: str,
    leagues: list[str],
    max_matches: int,
    future_only: bool = True,
    include_finished: bool = False,
    allow_unknown_kickoff: bool = False,
) -> Path:
    return get_settings().data_dir / "cache" / _cache_key(
        slate_date, leagues, max_matches, future_only, include_finished, allow_unknown_kickoff
    )


def save_web_slate(slate: WebSlate) -> Path:
    settings = get_settings()
    slates_dir = settings.data_dir / "slates"
    slates_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = slates_dir / f"slate-{slate.slate_date.replace('-', '')}-{timestamp}.json"
    path.write_text(json.dumps(slate.model_dump(mode="json"), indent=2), encoding="utf-8")
    return path


def load_cached_web_slate(
    slate_date: str,
    leagues: list[str],
    max_matches: int,
    future_only: bool = True,
    include_finished: bool = False,
    allow_unknown_kickoff: bool = False,
) -> WebSlate | None:
    path = slate_cache_path(slate_date, leagues, max_matches, future_only, include_finished, allow_unknown_kickoff)
    if not path.exists():
        return None
    return WebSlate.model_validate_json(path.read_text(encoding="utf-8"))


def cache_web_slate(
    slate: WebSlate,
    max_matches: int,
    future_only: bool = True,
    include_finished: bool = False,
    allow_unknown_kickoff: bool = False,
) -> Path:
    path = slate_cache_path(
        slate.slate_date,
        slate.leagues_requested,
        max_matches,
        future_only,
        include_finished,
        allow_unknown_kickoff,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(slate.model_dump(mode="json"), indent=2), encoding="utf-8")
    return path


def dry_run_slate(slate_date: str, leagues_value: str, max_matches: int) -> WebSlate:
    leagues = resolve_leagues(leagues_value)
    return WebSlate(
        slate_date=slate_date,
        generated_at_utc=_now_utc(),
        current_time_utc=_now_utc(),
        leagues_requested=leagues,
        matches=[],
        excluded_matches=[],
        source_summaries=[],
        slate_confidence=0.0,
        warnings=[
            "Dry run: no OpenAI web_search call made. Use --no-dry-run to fetch live public-web fixtures."
        ],
    )


def _instructions() -> str:
    return """You find today's soccer fixtures from the public web using hosted web_search.

Research instructions:
- Search current date + league + fixtures.
- Prioritize official league pages, official club pages, reputable sports sites, major scoreboard sites, and current fixture pages.
- Avoid stale pages.
- If a match date is unclear, mark fixture_confidence low.
- If a match appears to be yesterday/tomorrow due to timezone ambiguity, flag it in warnings or notes.
- Classify kickoff_status as upcoming, live, finished, or unknown.
- If a source says FT, full-time, final, recap, result, or shows a post-match scoreline, set kickoff_status to finished.
- If kickoff_time_utc is known and it is before the current time, set kickoff_status to live or finished, not upcoming.
- Use exclude_reason when a fixture should be skipped for betting.
- Do not hallucinate fixtures.
- Return only the structured WebSlate."""


def _prompt(slate_date: str, leagues: list[str], max_matches: int) -> str:
    return (
        f"Find soccer fixtures for date {slate_date} in these leagues:\n"
        + "\n".join(f"- {league}" for league in leagues)
        + f"\n\nCurrent UTC time is {_now_utc()}.\n"
        + f"Return at most {max_matches} scheduled matches with source URLs, kickoff status, and confidence."
    )


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _text_indicates_finished(match: WebMatchCandidate) -> bool:
    text = " ".join(
        [
            match.match_name,
            match.fixture_status,
            match.kickoff_status,
            match.notes,
            " ".join(match.source_urls),
        ]
    ).lower()
    if FT_PATTERN.search(text) or any(term in text for term in FINISHED_TERMS):
        return True
    return bool(SCORELINE_PATTERN.search(text))


def _match_text(match: WebMatchCandidate) -> str:
    return " ".join(
        [
            match.match_name,
            match.fixture_status,
            match.kickoff_status,
            match.notes,
            match.kickoff_time_local or "",
            " ".join(match.source_urls),
        ]
    ).lower()


def _text_explicitly_upcoming(match: WebMatchCandidate) -> bool:
    text = " ".join([match.notes, match.kickoff_time_local or "", " ".join(match.source_urls)]).lower()
    return any(term in text for term in UPCOMING_TERMS)


def _local_time_has_timezone(match: WebMatchCandidate) -> bool:
    if not match.kickoff_time_local:
        return False
    text = match.kickoff_time_local.lower()
    return any(marker in text for marker in TIMEZONE_MARKERS)


def _is_european_league(match: WebMatchCandidate) -> bool:
    text = f"{match.league} {match.country or ''}"
    return any(marker.lower() in text.lower() for marker in EUROPEAN_MARKERS)


def classify_match_kickoff_status(match: WebMatchCandidate, current_time_utc: str) -> WebMatchCandidate:
    now = _parse_utc(current_time_utc) or datetime.now(timezone.utc)
    kickoff = _parse_utc(match.kickoff_time_utc)
    original_status = match.kickoff_status

    if _text_indicates_finished(match):
        match.kickoff_status = "finished"
    elif kickoff is not None:
        if kickoff > now:
            match.kickoff_status = "upcoming"
        elif now - kickoff <= timedelta(hours=2, minutes=30):
            match.kickoff_status = "live"
        else:
            match.kickoff_status = "finished"
    elif match.kickoff_time_local and not _local_time_has_timezone(match):
        match.kickoff_status = "unknown"
        match.exclude_reason = (
            match.exclude_reason
            or "Kickoff is only listed in local time without a timezone; cannot verify it is upcoming."
        )
    elif original_status == "upcoming" and _text_explicitly_upcoming(match):
        match.kickoff_status = "upcoming"
    elif match.kickoff_status not in {"upcoming", "live", "finished"}:
        match.kickoff_status = "unknown"
    elif match.kickoff_status == "upcoming" and not _text_explicitly_upcoming(match):
        match.kickoff_status = "unknown"

    if match.fixture_status == "postponed":
        match.exclude_reason = match.exclude_reason or "Fixture is postponed."
    elif match.kickoff_status == "finished":
        match.exclude_reason = match.exclude_reason or "Fixture is already finished."
    elif match.kickoff_status == "live":
        match.exclude_reason = match.exclude_reason or "Fixture is already live."
    elif match.kickoff_status == "unknown":
        if now.hour >= 20 and _is_european_league(match):
            match.exclude_reason = (
                match.exclude_reason
                or "Kickoff time/status unknown after 20:00 UTC for a European league; skipping by default."
            )
        else:
            match.exclude_reason = match.exclude_reason or "Kickoff time/status unknown; skipping by default."
    elif original_status != match.kickoff_status:
        match.exclude_reason = None
    return match


def filter_slate_matches(
    slate: WebSlate,
    *,
    future_only: bool = True,
    include_finished: bool = False,
    allow_unknown_kickoff: bool = False,
) -> WebSlate:
    current_time = slate.current_time_utc or _now_utc()
    slate.current_time_utc = current_time
    included: list[WebMatchCandidate] = []
    excluded: list[WebMatchCandidate] = []

    for match in slate.matches:
        match = classify_match_kickoff_status(match, current_time)
        should_exclude = False
        if future_only and not include_finished:
            should_exclude = match.kickoff_status in {"live", "finished"} or (
                match.kickoff_status == "unknown" and not allow_unknown_kickoff
            )
        if should_exclude:
            excluded.append(match)
        else:
            included.append(match)

    slate.matches = included
    slate.excluded_matches = [*slate.excluded_matches, *excluded]
    return slate


def find_web_slate(
    slate_date: str,
    leagues_value: str,
    max_matches: int,
    *,
    dry_run: bool = True,
    skip_existing: bool = True,
    future_only: bool = True,
    include_finished: bool = False,
    allow_unknown_kickoff: bool = False,
) -> tuple[WebSlate, bool]:
    leagues = resolve_leagues(leagues_value)
    if skip_existing:
        cached = load_cached_web_slate(
            slate_date,
            leagues,
            max_matches,
            future_only,
            include_finished,
            allow_unknown_kickoff,
        )
        if cached is not None:
            if future_only and not include_finished and not allow_unknown_kickoff:
                cached = filter_slate_matches(
                    cached,
                    future_only=future_only,
                    include_finished=include_finished,
                    allow_unknown_kickoff=allow_unknown_kickoff,
                )
            return cached, True

    if dry_run:
        return dry_run_slate(slate_date, leagues_value, max_matches), False

    settings = get_settings()
    api_key = settings.require_openai_api_key()
    client = OpenAI(api_key=api_key)
    try:
        response = client.responses.parse(
            model=settings.openai_model_research,
            instructions=_instructions(),
            input=_prompt(slate_date, leagues, max_matches),
            tools=[{"type": "web_search", "search_context_size": "high"}],
            include=["web_search_call.action.sources"],
            text_format=WebSlate,
        )
    except Exception as exc:
        raise WebSlateError(
            "OpenAI web_search slate discovery failed. Try manual research mode or rerun later."
        ) from exc

    slate = response.output_parsed
    if slate is None:
        raise WebSlateError("OpenAI returned no structured WebSlate.")

    slate.current_time_utc = slate.current_time_utc or _now_utc()
    slate = filter_slate_matches(
        slate,
        future_only=future_only,
        include_finished=include_finished,
        allow_unknown_kickoff=allow_unknown_kickoff,
    )
    slate.matches = slate.matches[:max_matches]
    slate.source_summaries = merge_source_summaries(slate.source_summaries, extract_source_summaries(response))
    cache_web_slate(slate, max_matches, future_only, include_finished, allow_unknown_kickoff)
    return slate, False
