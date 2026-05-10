from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from app.config import get_settings
from app.dossier import slugify
from app.schemas import WebMatchCandidate, WebOddsSnapshot, WebSlate
from app.source_logger import extract_source_summaries, merge_source_summaries
from app.web_slate_finder import find_web_slate


class OddsCheckError(RuntimeError):
    pass


def _cache_path(match: WebMatchCandidate, slate_date: str) -> Path:
    return get_settings().data_dir / "cache" / f"odds-check-{slate_date}-{slugify(match.match_name)}.json"


def load_cached_odds_check(match: WebMatchCandidate, slate_date: str) -> WebOddsSnapshot | None:
    path = _cache_path(match, slate_date)
    if not path.exists():
        return None
    return WebOddsSnapshot.model_validate_json(path.read_text(encoding="utf-8"))


def cache_odds_check(snapshot: WebOddsSnapshot, match: WebMatchCandidate, slate_date: str) -> Path:
    path = _cache_path(match, slate_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot.model_dump(mode="json"), indent=2), encoding="utf-8")
    return path


def dry_odds_check(match: WebMatchCandidate) -> WebOddsSnapshot:
    return WebOddsSnapshot(
        match_name=match.match_name,
        home_team=match.home_team,
        away_team=match.away_team,
        league=match.league,
        odds_timestamp_utc=datetime.now(timezone.utc).isoformat(),
        home_american=None,
        draw_american=None,
        away_american=None,
        odds_format_original="unknown",
        source_summaries=[],
        source_urls=[],
        bookmaker_or_site=None,
        odds_confidence=0.0,
        odds_recency_score=0.0,
        warnings=["Dry run: no odds-check OpenAI call made."],
        all_found_prices_json="{}",
    )


def odds_check_skip_reason(snapshot: WebOddsSnapshot, *, confidence_threshold: float = 0.65) -> str | None:
    if not snapshot.has_complete_1x2():
        return "Missing complete 1X2 odds."
    if snapshot.odds_confidence < confidence_threshold:
        return f"Odds confidence {snapshot.odds_confidence:.2f} below {confidence_threshold:.2f}."
    return None


def check_match_odds(
    match: WebMatchCandidate,
    slate_date: str,
    *,
    dry_run: bool = False,
    skip_existing: bool = True,
) -> tuple[WebOddsSnapshot, bool]:
    if skip_existing:
        cached = load_cached_odds_check(match, slate_date)
        if cached is not None:
            return cached, True
    if dry_run:
        return dry_odds_check(match), False

    settings = get_settings()
    client = OpenAI(api_key=settings.require_openai_api_key())
    prompt = f"""Find current public 1X2 soccer odds for this specific fixture.

Date: {slate_date}
Match: {match.match_name}
Home: {match.home_team}
Away: {match.away_team}
League: {match.league}
Kickoff UTC: {match.kickoff_time_utc or "unknown"}

Return complete home/draw/away American odds only if clearly available. Do not guess."""
    try:
        response = client.responses.parse(
            model=settings.openai_model_scan,
            instructions=(
                "You are a cheap odds availability checker. Use hosted web_search briefly to find current public "
                "1X2 odds for the exact fixture. Prefer clear odds pages. If home/draw/away are missing, stale, "
                "or ambiguous, return null prices and low odds_confidence. Return WebOddsSnapshot only."
            ),
            input=prompt,
            tools=[{"type": "web_search", "search_context_size": "low"}],
            include=["web_search_call.action.sources"],
            text_format=WebOddsSnapshot,
        )
    except Exception as exc:
        raise OddsCheckError(f"Odds check failed for {match.match_name}.") from exc

    snapshot = response.output_parsed
    if snapshot is None:
        raise OddsCheckError(f"OpenAI returned no WebOddsSnapshot for {match.match_name}.")
    snapshot.source_summaries = merge_source_summaries(snapshot.source_summaries, extract_source_summaries(response))
    if not snapshot.source_urls:
        snapshot.source_urls = [source.url for source in snapshot.source_summaries if source.url]
    cache_odds_check(snapshot, match, slate_date)
    return snapshot, False


def odds_check_slate(
    slate_date: str,
    leagues: str,
    max_matches: int,
    *,
    dry_run: bool = True,
    skip_existing: bool = True,
    future_only: bool = True,
    include_finished: bool = False,
    allow_unknown_kickoff: bool = False,
    refresh_slate: bool = False,
    refresh_odds: bool = False,
) -> tuple[WebSlate, list[tuple[WebMatchCandidate, WebOddsSnapshot, bool]]]:
    slate, _ = find_web_slate(
        slate_date,
        leagues,
        max_matches,
        dry_run=dry_run,
        skip_existing=skip_existing and not refresh_slate,
        future_only=future_only,
        include_finished=include_finished,
        allow_unknown_kickoff=allow_unknown_kickoff,
    )
    snapshots: list[tuple[WebMatchCandidate, WebOddsSnapshot, bool]] = []
    for match in slate.matches:
        if match.kickoff_status != "upcoming" and not allow_unknown_kickoff:
            continue
        snapshot, cache_hit = check_match_odds(
            match,
            slate_date,
            dry_run=dry_run,
            skip_existing=skip_existing and not refresh_odds,
        )
        snapshots.append((match, snapshot, cache_hit))
    return slate, snapshots
