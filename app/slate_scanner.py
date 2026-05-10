from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from app.config import get_settings
from app.dossier import slugify
from app.schemas import ScanDecision, WebMatchCandidate, WebSlate
from app.league_config import resolve_leagues
from app.odds_checker import check_match_odds, odds_check_skip_reason
from app.web_slate_finder import find_web_slate, load_cached_web_slate


class SlateScanError(RuntimeError):
    pass


def _cache_path(match: WebMatchCandidate, slate_date: str) -> Path:
    return get_settings().data_dir / "cache" / f"scan-{slate_date}-{slugify(match.match_name)}.json"


def load_cached_scan_decision(match: WebMatchCandidate, slate_date: str) -> ScanDecision | None:
    path = _cache_path(match, slate_date)
    if not path.exists():
        return None
    return ScanDecision.model_validate_json(path.read_text(encoding="utf-8"))


def cache_scan_decision(decision: ScanDecision, match: WebMatchCandidate, slate_date: str) -> Path:
    path = _cache_path(match, slate_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decision.model_dump(mode="json"), indent=2), encoding="utf-8")
    return path


def dry_scan_decision(match: WebMatchCandidate) -> ScanDecision:
    return ScanDecision(
        match_name=match.match_name,
        home_team=match.home_team,
        away_team=match.away_team,
        league=match.league,
        should_full_handicap=False,
        reason="Dry run: no OpenAI scan call made.",
        data_quality="low",
        possible_edge_side="none",
        estimated_edge_band="none",
        confidence=0.0,
        warnings=["Dry run scan decision."],
    )


def scan_match(match: WebMatchCandidate, slate_date: str, *, dry_run: bool, skip_existing: bool) -> tuple[ScanDecision, bool]:
    if skip_existing:
        cached = load_cached_scan_decision(match, slate_date)
        if cached is not None:
            return cached, True
    if dry_run:
        return dry_scan_decision(match), False

    settings = get_settings()
    client = OpenAI(api_key=settings.require_openai_api_key())
    prompt = f"""Cheap first-pass betting scan.

Match: {match.match_name}
Home: {match.home_team}
Away: {match.away_team}
League: {match.league}
Kickoff UTC: {match.kickoff_time_utc or "unknown"}
Fixture confidence: {match.fixture_confidence:.2f}

Decide whether this match deserves full handicap research. Do not recommend a bet."""
    try:
        response = client.responses.parse(
            model=settings.openai_model_scan,
            instructions=(
                "You are a cheap first-pass soccer betting scanner. Use hosted web_search only enough to assess "
                "whether data quality and possible market edge justify full handicap work. Return ScanDecision only."
            ),
            input=prompt,
            tools=[{"type": "web_search", "search_context_size": "low"}],
            text_format=ScanDecision,
        )
    except Exception as exc:
        raise SlateScanError(f"Scan failed for {match.match_name}.") from exc
    decision = response.output_parsed
    if decision is None:
        raise SlateScanError(f"OpenAI returned no ScanDecision for {match.match_name}.")
    cache_scan_decision(decision, match, slate_date)
    return decision, False


def save_shortlist(slate_date: str, decisions: list[ScanDecision]) -> Path:
    slates_dir = get_settings().data_dir / "slates"
    slates_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = slates_dir / f"shortlist-{slate_date.replace('-', '')}-{timestamp}.json"
    shortlisted = [decision for decision in decisions if decision.is_shortlisted()]
    path.write_text(json.dumps([decision.model_dump(mode="json") for decision in shortlisted], indent=2), encoding="utf-8")
    return path


def scan_slate(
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
    refresh_scan: bool = False,
    refresh_odds: bool = False,
) -> tuple[WebSlate, list[ScanDecision], Path]:
    cached = None
    if dry_run and skip_existing and not refresh_slate:
        cached = load_cached_web_slate(
            slate_date,
            resolve_leagues(leagues),
            max_matches,
            future_only=future_only,
            include_finished=include_finished,
            allow_unknown_kickoff=allow_unknown_kickoff,
        )
    if cached is not None:
        slate = cached
    else:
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
    decisions: list[ScanDecision] = []
    for match in slate.matches:
        if match.kickoff_status != "upcoming" and not allow_unknown_kickoff:
            continue
        odds, _ = check_match_odds(
            match,
            slate_date,
            dry_run=dry_run,
            skip_existing=skip_existing and not refresh_odds,
        )
        if odds_check_skip_reason(odds) is not None:
            continue
        decision, _ = scan_match(match, slate_date, dry_run=dry_run, skip_existing=skip_existing and not refresh_scan)
        decisions.append(decision)
    path = save_shortlist(slate_date, decisions)
    return slate, decisions, path
