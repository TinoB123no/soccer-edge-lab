from __future__ import annotations

import json
import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.bet_tracker import BetThresholds, bet_rejection_reason, log_recommended_bet
from app.config import get_settings
from app.cost_estimator import RunMode, estimate_daily_cost
from app.dossier import build_match_packet
from app.handicapper import handicap_match
from app.league_config import league_liquidity_level
from app.logger import log_prediction
from app.match_packet_researcher import packet_to_odds_snapshot, packet_to_research_dossier, research_match_packet
from app.odds import normalize_no_vig, break_even_probability_from_american
from app.odds_checker import check_match_odds, odds_check_skip_reason
from app.researcher import dossier_to_markdown, save_research_dossier
from app.schemas import HandicapOutput, MarketOdds, MarketProbabilities, ScanDecision, WebMatchCandidate, WebOddsSnapshot
from app.slate_scanner import save_shortlist, scan_match
from app.web_slate_finder import find_web_slate, save_web_slate


@dataclass
class DailyRunOptions:
    slate_date: str
    leagues: str
    max_matches: int
    dry_run: bool
    research_only: bool
    handicap_only: bool
    skip_existing: bool
    min_edge: float
    min_ev: float
    min_confidence: float
    require_confirmed_odds: bool
    mode: RunMode = "scan-first"
    max_full_handicaps: int = 5
    future_only: bool = True
    include_finished: bool = False
    allow_unknown_kickoff: bool = False
    refresh_slate: bool = False
    refresh_research: bool = False
    refresh_handicap: bool = False


@dataclass
class DailyRunResult:
    slate_date: str
    mode: str = "scan-first"
    slate_path: str = ""
    errors_path: str = ""
    shortlist_path: str = ""
    matches_found: int = 0
    total_found: int = 0
    upcoming_count: int = 0
    eligible_upcoming: int = 0
    matches_skipped: int = 0
    skipped_finished_live: int = 0
    skipped_unknown_kickoff: int = 0
    skipped_fixture_confidence: int = 0
    odds_checked: int = 0
    skipped_missing_or_low_confidence_odds: int = 0
    scanned: int = 0
    shortlisted: int = 0
    full_match_packets_run: int = 0
    matches_researched: int = 0
    matches_handicapped: int = 0
    handicaps_run: int = 0
    full_handicaps_planned: int = 0
    no_bets: int = 0
    recommended_bets: int = 0
    bets_logged: int = 0
    estimated_call_count: int = 0
    estimated_web_search_calls: int = 0
    estimated_model_calls: int = 0
    cached_calls: int = 0
    cached_calls_reused: int = 0
    new_calls: int = 0
    new_calls_made: int = 0
    failures: list[dict[str, str]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    no_bet_predictions: list[dict[str, str]] = field(default_factory=list)
    recommended_bet_rows: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    upcoming_matches: list[dict[str, str]] = field(default_factory=list)
    scan_decisions: list[dict[str, str | bool | float]] = field(default_factory=list)
    scan_shortlist: list[dict[str, str | bool | float]] = field(default_factory=list)
    odds_checks: list[dict[str, str | bool | float | None]] = field(default_factory=list)
    final_statuses: list[dict[str, str]] = field(default_factory=list)


def _market_no_vig_from_odds(odds: MarketOdds) -> MarketProbabilities:
    raw = {
        "home": break_even_probability_from_american(odds.home_american),
        "draw": break_even_probability_from_american(odds.draw_american),
        "away": break_even_probability_from_american(odds.away_american),
    }
    return MarketProbabilities(**normalize_no_vig(raw))


def _already_processed(match: WebMatchCandidate, slate_date: str) -> bool:
    path = get_settings().data_dir / "predictions.csv"
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8", errors="ignore")
    return slate_date in text and match.match_name in text


def _prediction_cache_path(
    match: WebMatchCandidate,
    slate_date: str,
    market_odds: MarketOdds | None = None,
    suffix: str = "",
) -> Path:
    from app.dossier import slugify

    odds_part = ""
    if market_odds is not None:
        payload = json.dumps(market_odds.model_dump(mode="json"), sort_keys=True)
        odds_part = "-" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    return get_settings().data_dir / "cache" / (
        f"prediction-{slate_date}-{slugify(match.match_name)}{odds_part}{suffix}.json"
    )


def _load_prediction_cache(
    match: WebMatchCandidate,
    slate_date: str,
    market_odds: MarketOdds | None = None,
) -> HandicapOutput | None:
    path = _prediction_cache_path(match, slate_date, market_odds)
    if not path.exists():
        return None
    return HandicapOutput.model_validate_json(path.read_text(encoding="utf-8"))


def _cache_prediction(
    match: WebMatchCandidate,
    slate_date: str,
    output: HandicapOutput,
    market_odds: MarketOdds | None = None,
    suffix: str = "",
) -> None:
    path = _prediction_cache_path(match, slate_date, market_odds, suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output.model_dump(mode="json"), indent=2), encoding="utf-8")


def _skip_reason_for_match(match: WebMatchCandidate, options: DailyRunOptions) -> str | None:
    if not options.include_finished and match.kickoff_status in {"live", "finished"}:
        return match.exclude_reason or f"Skipped {match.kickoff_status} fixture."
    if match.fixture_status == "postponed":
        return match.exclude_reason or "Fixture is postponed."
    if match.fixture_confidence < 0.70:
        return match.exclude_reason or f"Fixture confidence {match.fixture_confidence:.2f} below 0.70."
    if (
        options.future_only
        and not options.include_finished
        and match.kickoff_status == "unknown"
        and not options.allow_unknown_kickoff
    ):
        return match.exclude_reason or "Kickoff time/status unknown; skipping by default."
    return None


def _set_final_status(
    result: DailyRunResult,
    match: WebMatchCandidate,
    status: str,
    reason: str,
    *,
    stage_history: str = "",
) -> None:
    result.final_statuses = [item for item in result.final_statuses if item.get("match_name") != match.match_name]
    row = {
        "match_name": match.match_name,
        "home_team": match.home_team,
        "away_team": match.away_team,
        "league": match.league,
        "final_processing_status": status,
        "reason": reason,
        "stage_history": stage_history,
    }
    result.final_statuses.append(row)
    result.skipped = [
        item
        for item in result.skipped
        if item.get("match_name") != match.match_name
    ]
    if status.startswith("skipped_") or status in {"scanned_not_shortlisted", "researched_not_handicapped", "failed"}:
        result.skipped.append({"match_name": match.match_name, "reason": reason, "final_processing_status": status})


def _status_for_skip(match: WebMatchCandidate, reason: str) -> str:
    if match.kickoff_status == "finished":
        return "skipped_finished"
    if match.kickoff_status == "live":
        return "skipped_live"
    lower = reason.lower()
    if match.kickoff_status == "unknown" or "unknown" in lower or "timezone" in lower:
        return "skipped_unknown_kickoff"
    if "fixture confidence" in lower or "below 0.70" in lower:
        return "skipped_low_fixture_confidence"
    return "skipped_low_fixture_confidence"


def _set_odds_status(
    result: DailyRunResult,
    match: WebMatchCandidate,
    reason: str,
    *,
    stage_history: str = "",
) -> None:
    status = "skipped_missing_odds" if "missing" in reason.lower() or "complete" in reason.lower() else "skipped_low_odds_confidence"
    _set_final_status(result, match, status, reason, stage_history=stage_history)


def _scan_decision_row(decision: ScanDecision) -> dict[str, str | bool | float]:
    return {
        "match_name": decision.match_name,
        "league": decision.league,
        "should_full_handicap": decision.should_full_handicap,
        "possible_edge_side": decision.possible_edge_side,
        "estimated_edge_band": decision.estimated_edge_band,
        "data_quality": decision.data_quality,
        "confidence": decision.confidence,
        "reason": decision.reason,
    }


def _best_ev(output: HandicapOutput) -> float:
    return max(
        output.price_math.ev_home_at_listed_odds,
        output.price_math.ev_draw_at_listed_odds,
        output.price_math.ev_away_at_listed_odds,
    )


def _append_packet_warnings(result: DailyRunResult, match: WebMatchCandidate, odds_snapshot: WebOddsSnapshot) -> None:
    for warning in odds_snapshot.warnings:
        result.warnings.append(f"{match.match_name}: {warning}")


def _odds_check_row(match: WebMatchCandidate, snapshot: WebOddsSnapshot, cache_hit: bool) -> dict[str, str | bool | float | None]:
    return {
        "match_name": match.match_name,
        "home_american": snapshot.home_american,
        "draw_american": snapshot.draw_american,
        "away_american": snapshot.away_american,
        "complete_1x2": snapshot.has_complete_1x2(),
        "odds_confidence": snapshot.odds_confidence,
        "source": snapshot.bookmaker_or_site or (snapshot.source_urls[0] if snapshot.source_urls else ""),
        "warnings": "; ".join(snapshot.warnings),
        "cache_hit": cache_hit,
    }


def _sync_summary_counts(result: DailyRunResult) -> None:
    statuses = [item.get("final_processing_status", "") for item in result.final_statuses]
    result.total_found = result.matches_found
    result.eligible_upcoming = result.upcoming_count
    result.skipped_finished_live = sum(status in {"skipped_finished", "skipped_live"} for status in statuses)
    result.skipped_unknown_kickoff = statuses.count("skipped_unknown_kickoff")
    result.skipped_fixture_confidence = statuses.count("skipped_low_fixture_confidence")
    result.skipped_missing_or_low_confidence_odds = sum(
        status in {"skipped_missing_odds", "skipped_low_odds_confidence"} for status in statuses
    )
    result.scanned = len(result.scan_decisions)
    result.shortlisted = len(result.scan_shortlist)
    result.handicaps_run = result.matches_handicapped
    result.bets_logged = result.recommended_bets
    result.matches_skipped = sum(
        status.startswith("skipped_") or status in {"scanned_not_shortlisted", "researched_not_handicapped"}
        for status in statuses
    )
    result.cached_calls_reused = result.cached_calls
    result.new_calls_made = result.new_calls


def _save_errors(result: DailyRunResult) -> str:
    if not result.failures:
        return ""
    settings = get_settings()
    slates_dir = settings.data_dir / "slates"
    slates_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = slates_dir / f"errors-{result.slate_date.replace('-', '')}-{timestamp}.json"
    path.write_text(json.dumps(result.failures, indent=2), encoding="utf-8")
    return str(path)


def save_daily_run_result(result: DailyRunResult) -> Path:
    settings = get_settings()
    slates_dir = settings.data_dir / "slates"
    slates_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = slates_dir / f"run-{result.slate_date.replace('-', '')}-{timestamp}.json"
    path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return path


def run_daily_slate(options: DailyRunOptions) -> DailyRunResult:
    estimate = estimate_daily_cost(options.max_matches, options.mode, options.max_full_handicaps)
    result = DailyRunResult(
        slate_date=options.slate_date,
        mode=options.mode,
        estimated_call_count=estimate.estimated_api_calls,
        estimated_web_search_calls=estimate.web_search_calls,
        estimated_model_calls=estimate.model_calls,
    )
    slate, cache_hit = find_web_slate(
        options.slate_date,
        options.leagues,
        options.max_matches,
        dry_run=options.dry_run,
        skip_existing=options.skip_existing and not options.refresh_slate,
        future_only=options.future_only,
        include_finished=options.include_finished,
        allow_unknown_kickoff=options.allow_unknown_kickoff,
    )
    if cache_hit:
        result.cached_calls += 1
        result.warnings.append("Reused cached web slate.")
    elif not options.dry_run:
        result.new_calls += 1

    result.slate_path = str(save_web_slate(slate))
    result.matches_found = len(slate.matches) + len(slate.excluded_matches)
    result.upcoming_count = len([match for match in slate.matches if match.kickoff_status == "upcoming"])
    result.warnings.extend(slate.warnings)
    result.upcoming_matches = [
        {
            "match_name": match.match_name,
            "league": match.league,
            "kickoff": match.kickoff_time_local or match.kickoff_time_utc or "unknown",
            "fixture_confidence": f"{match.fixture_confidence:.2f}",
        }
        for match in slate.matches
    ]

    for match in slate.excluded_matches:
        reason = match.exclude_reason or f"Excluded by kickoff status: {match.kickoff_status}."
        _set_final_status(result, match, _status_for_skip(match, reason), reason)

    if options.dry_run:
        result.warnings.append("Daily dry run stopped after slate planning; no odds, research, scan, or handicap API calls made.")
        _sync_summary_counts(result)
        save_daily_run_result(result)
        return result

    thresholds = BetThresholds(options.min_edge, options.min_ev, options.min_confidence)
    eligible_matches: list[WebMatchCandidate] = []
    for match in slate.matches:
        reason = _skip_reason_for_match(match, options)
        if reason:
            _set_final_status(result, match, _status_for_skip(match, reason), reason)
            continue
        if options.skip_existing and _already_processed(match, options.slate_date):
            _set_final_status(result, match, "researched_not_handicapped", "Already processed today.")
            continue
        eligible_matches.append(match)

    odds_ready: list[tuple[WebMatchCandidate, WebOddsSnapshot]] = []
    for match in eligible_matches:
        try:
            odds_snapshot, odds_cache_hit = check_match_odds(
                match,
                options.slate_date,
                dry_run=False,
                skip_existing=options.skip_existing and not options.refresh_research,
            )
            result.odds_checked += 1
            result.odds_checks.append(_odds_check_row(match, odds_snapshot, odds_cache_hit))
            if odds_cache_hit:
                result.cached_calls += 1
                result.warnings.append(f"Reused cached odds check for {match.match_name}.")
            else:
                result.new_calls += 1
            odds_skip = odds_check_skip_reason(
                odds_snapshot,
                confidence_threshold=0.65 if options.require_confirmed_odds else 0.0,
            )
            if odds_skip:
                _set_odds_status(result, match, odds_skip)
                continue
            odds_ready.append((match, odds_snapshot))
        except Exception as exc:
            result.failures.append({"match_name": match.match_name, "error": str(exc)})
            _set_final_status(result, match, "failed", str(exc))

    selected: list[tuple[WebMatchCandidate, WebOddsSnapshot, str]] = []
    if options.mode == "scan-first":
        decisions_by_match: dict[str, ScanDecision] = {}
        for match, odds_snapshot in odds_ready:
            try:
                decision, scan_cache_hit = scan_match(
                    match,
                    options.slate_date,
                    dry_run=False,
                    skip_existing=options.skip_existing and not options.refresh_research,
                )
                if scan_cache_hit:
                    result.cached_calls += 1
                    result.warnings.append(f"Reused cached scan decision for {match.match_name}.")
                else:
                    result.new_calls += 1
                decisions_by_match[match.match_name] = decision
                decision_row = _scan_decision_row(decision)
                result.scan_decisions.append(decision_row)
                if decision.is_shortlisted():
                    result.scan_shortlist.append(decision_row)
                    selected.append((match, odds_snapshot, "shortlisted_by_scan"))
                else:
                    _set_final_status(result, match, "scanned_not_shortlisted", decision.reason)
            except Exception as exc:
                result.failures.append({"match_name": match.match_name, "error": str(exc)})
                _set_final_status(result, match, "failed", str(exc))
        result.shortlist_path = str(save_shortlist(options.slate_date, list(decisions_by_match.values())))
        kept = selected[: options.max_full_handicaps]
        for match, _, _ in selected[options.max_full_handicaps :]:
            _set_final_status(result, match, "shortlisted", "Shortlisted by scan but not run because max-full-handicaps cap was reached.")
        selected = kept
    elif options.mode in {"direct", "full"}:
        selected = [(match, odds_snapshot, "odds_checked") for match, odds_snapshot in odds_ready]
    else:
        raise ValueError("Daily run mode must be one of: direct, full, scan-first.")

    result.full_handicaps_planned = len(selected)

    for match, preliminary_odds, stage_history in selected:
        try:
            packet, packet_cache_hit = research_match_packet(
                match,
                options.slate_date,
                skip_existing=options.skip_existing and not options.refresh_research,
                allow_non_upcoming=options.include_finished,
            )
            result.full_match_packets_run += 1
            if packet_cache_hit:
                result.cached_calls += 1
                result.warnings.append(f"Reused cached match packet for {match.match_name}.")
            else:
                result.new_calls += 1

            odds_snapshot = packet_to_odds_snapshot(packet)
            _append_packet_warnings(result, match, odds_snapshot)
            packet_skip = packet.skip_recommendation.reason if packet.skip_recommendation.should_skip else None
            if packet_skip or not packet.odds.has_complete_1x2():
                reason = packet_skip or "Missing complete 1X2 odds."
                if "odds" in reason.lower() or "1x2" in reason.lower() or "missing" in reason.lower():
                    _set_odds_status(
                        result,
                        match,
                        reason,
                        stage_history=f"{stage_history}, skipped_before_handicap_missing_odds",
                    )
                else:
                    _set_final_status(result, match, "researched_not_handicapped", reason, stage_history=stage_history)
                continue
            if options.require_confirmed_odds and packet.odds.odds_confidence < 0.65:
                _set_odds_status(
                    result,
                    match,
                    f"Odds confidence {packet.odds.odds_confidence:.2f} below 0.65.",
                    stage_history=f"{stage_history}, skipped_before_handicap_low_odds_confidence",
                )
                continue

            market_odds = MarketOdds(
                home_american=float(packet.odds.home_american),
                draw_american=float(packet.odds.draw_american),
                away_american=float(packet.odds.away_american),
            )
            market_no_vig = _market_no_vig_from_odds(market_odds)
            dossier = packet_to_research_dossier(packet, market_odds, market_no_vig, options.slate_date)
            result.matches_researched += 1
            dossier_path, _ = save_research_dossier(dossier)

            if options.research_only:
                _set_final_status(result, match, "researched_not_handicapped", "Research-only mode.", stage_history=stage_history)
                continue

            match_packet_text = build_match_packet(
                match_name=match.match_name,
                home_team=match.home_team,
                away_team=match.away_team,
                market_odds=market_odds,
                market_no_vig=market_no_vig,
                dossier_text=dossier_to_markdown(dossier),
                tactical_notes=(
                    f"Daily web slate run. Preliminary odds confidence {preliminary_odds.odds_confidence:.2f}. "
                    f"Match-packet odds confidence {odds_snapshot.odds_confidence:.2f}. "
                    f"Fixture confidence {match.fixture_confidence:.2f}. League liquidity "
                    f"{league_liquidity_level(match.league)}."
                ),
            )
            output = (
                _load_prediction_cache(match, options.slate_date, market_odds)
                if options.skip_existing and not options.refresh_handicap
                else None
            )
            if output is not None:
                result.cached_calls += 1
                result.warnings.append(f"Reused cached prediction for {match.match_name}.")
            else:
                output = handicap_match(match_packet_text, market_no_vig, market_odds)
                result.new_calls += 1
                if (
                    get_settings().use_deep_model_for_large_edges
                    and _best_ev(output) >= 0.04
                    and output.confidence >= 0.60
                ):
                    _cache_prediction(match, options.slate_date, output, market_odds, suffix="-cheap")
                    log_prediction(output, market_odds, dossier_path)
                    result.warnings.append(f"Logged cheap-model output before deep review for {match.match_name}.")
                    output = handicap_match(
                        match_packet_text,
                        market_no_vig,
                        market_odds,
                        model_override=get_settings().openai_model_deep,
                    )
                    result.new_calls += 1
                _cache_prediction(match, options.slate_date, output, market_odds)
            output.league_liquidity_level = league_liquidity_level(match.league)  # type: ignore[assignment]
            log_prediction(output, market_odds, dossier_path)
            result.matches_handicapped += 1

            rejection = bet_rejection_reason(
                output,
                odds_snapshot,
                match,
                research_confidence=dossier.research_confidence,
                thresholds=thresholds,
            )
            if rejection:
                result.no_bets += 1
                result.no_bet_predictions.append({"match_name": match.match_name, "reason": rejection})
                _set_final_status(result, match, "handicapped_no_bet", rejection, stage_history=stage_history)
                continue

            log_recommended_bet(
                output,
                odds_snapshot,
                match,
                slate_date=options.slate_date,
                research_confidence=dossier.research_confidence,
                fixture_confidence=match.fixture_confidence,
                dossier_path=str(dossier_path),
                prediction_row_id=f"{datetime.now(timezone.utc).isoformat()}:{match.match_name}",
                notes="Daily web slate runner recommendation; no bet was placed.",
            )
            result.recommended_bets += 1
            result.recommended_bet_rows.append({"match_name": match.match_name, "bet": output.recommended_bet})
            _set_final_status(result, match, "bet_logged", output.recommended_bet, stage_history=stage_history)
        except Exception as exc:
            result.failures.append({"match_name": match.match_name, "error": str(exc)})
            _set_final_status(result, match, "failed", str(exc), stage_history=stage_history)
            continue

    _sync_summary_counts(result)
    result.errors_path = _save_errors(result)
    save_daily_run_result(result)
    return result
