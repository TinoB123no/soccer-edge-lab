from __future__ import annotations

import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from app.bet_tracker import BET_FIELDS, BetThresholds, bet_rejection_reason, log_recommended_bet, read_bets
from app.cost_estimator import estimate_daily_cost
from app.daily_runner import DailyRunOptions, run_daily_slate
from app.main import app
from app.reporting import export_slate_report
from app.schemas import (
    HandicapOutput,
    MatchPacketResearch,
    MarketOdds,
    REQUIRED_FEATURE_CATEGORIES,
    ScanDecision,
    WebMatchCandidate,
    WebOddsSnapshot,
    WebSlate,
)
from app.web_odds_researcher import should_skip_for_odds
from app.web_slate_finder import filter_slate_matches


def _match() -> WebMatchCandidate:
    return WebMatchCandidate(
        match_name="Home FC vs Away FC",
        home_team="Home FC",
        away_team="Away FC",
        league="England Premier League",
        country="England",
        kickoff_time_utc="2099-05-09T14:00:00+00:00",
        fixture_status="scheduled",
        kickoff_status="upcoming",
        source_urls=["https://example.com/fixture"],
        fixture_confidence=0.9,
        notes="Synthetic match.",
    )


def _slate_with(matches: list[WebMatchCandidate]) -> WebSlate:
    return WebSlate(
        slate_date="2026-05-09",
        generated_at_utc="2026-05-09T12:00:00+00:00",
        current_time_utc="2026-05-09T15:00:00+00:00",
        leagues_requested=["England Premier League"],
        matches=matches,
        excluded_matches=[],
        slate_confidence=0.8,
        warnings=[],
    )


def _odds(confidence: float = 0.75, complete: bool = True) -> WebOddsSnapshot:
    return WebOddsSnapshot(
        match_name="Home FC vs Away FC",
        home_team="Home FC",
        away_team="Away FC",
        league="England Premier League",
        odds_timestamp_utc="2026-05-09T12:00:00+00:00",
        home_american=150 if complete else None,
        draw_american=285,
        away_american=160,
        odds_format_original="american",
        source_urls=["https://example.com/odds"],
        bookmaker_or_site="Example Odds",
        odds_confidence=confidence,
        odds_recency_score=0.8,
        warnings=[],
        all_found_prices_json="{}",
    )


def _packet(
    *,
    odds_confidence: float = 0.75,
    research_confidence: float = 0.7,
    complete: bool = True,
    should_skip: bool = False,
    reason: str = "",
) -> MatchPacketResearch:
    return MatchPacketResearch(
        match_name="Home FC vs Away FC",
        home_team="Home FC",
        away_team="Away FC",
        league="England Premier League",
        kickoff_time_utc="2099-05-09T14:00:00+00:00",
        fixture_confidence=0.9,
        odds={
            "home_american": 150 if complete else None,
            "draw_american": 285,
            "away_american": 160,
            "odds_format_original": "american",
            "bookmaker_or_site": "Example Odds",
            "odds_confidence": odds_confidence,
            "odds_recency_score": 0.8,
            "all_found_prices_json": "{}",
            "warnings": [],
        },
        research={
            "source_summaries": [
                {
                    "title": "Preview",
                    "url": "https://example.com/preview",
                    "date": "2026-05-09",
                    "source_quality_score": 0.8,
                    "recency_score": 0.8,
                    "summary": "Synthetic source.",
                }
            ],
            "injuries_suspensions": "No confirmed absences.",
            "confirmed_or_probable_lineups": "Probable lineups only.",
            "lineup_confidence": 0.6,
            "injury_confidence": 0.7,
            "team_motivation": "Normal.",
            "recent_form": "Mixed.",
            "tactical_notes": "Home possession, away transition.",
            "set_piece_notes": "No clear edge.",
            "pressing_notes": "Selective pressure.",
            "transition_notes": "Away counters matter.",
            "bench_notes": "Bench unknown.",
            "manager_coaching_notes": "No disruption.",
            "research_confidence": research_confidence,
            "source_warnings": [],
            "uncertainty_flags": ["Lineups unconfirmed."],
        },
        skip_recommendation={"should_skip": should_skip, "reason": reason},
    )


def _scan(match: WebMatchCandidate, *, shortlist: bool = True) -> ScanDecision:
    return ScanDecision(
        match_name=match.match_name,
        home_team=match.home_team,
        away_team=match.away_team,
        league=match.league,
        should_full_handicap=shortlist,
        reason="Synthetic shortlist." if shortlist else "No apparent price disagreement.",
        data_quality="medium" if shortlist else "low",
        possible_edge_side="home" if shortlist else "none",
        estimated_edge_band="small" if shortlist else "none",
        confidence=0.6 if shortlist else 0.2,
        warnings=[],
    )


def _output() -> HandicapOutput:
    return HandicapOutput(
        match_name="Home FC vs Away FC",
        home_team="Home FC",
        away_team="Away FC",
        market_no_vig={"home": 0.4, "draw": 0.28, "away": 0.32},
        fair_probabilities={"home": 0.43, "draw": 0.27, "away": 0.30},
        edge_home=0.03,
        edge_draw=-0.01,
        edge_away=-0.02,
        player_impacts=[],
        feature_checklist=[
            {
                "category": category,
                "edge_side": "none",
                "probability_impact": 0.0,
                "confidence": 0.3,
                "explanation": "Synthetic.",
            }
            for category in REQUIRED_FEATURE_CATEGORIES
        ],
        price_math={
            "listed_break_even_home": 0.4,
            "listed_break_even_draw": 0.2597,
            "listed_break_even_away": 0.3846,
            "fair_american_home": 132.56,
            "fair_american_draw": 270.37,
            "fair_american_away": 233.33,
            "ev_home_at_listed_odds": 0.075,
            "ev_draw_at_listed_odds": 0.0395,
            "ev_away_at_listed_odds": -0.22,
            "minimum_acceptable_odds_for_recommended_side": 132.56,
        },
        recommended_bet="Home FC (home) at listed odds",
        bet_size="small",
        confidence=0.62,
        variance_level="medium",
        league_liquidity_level="elite",
        main_drivers=[],
        anti_thesis=[],
        double_counting_warning="Synthetic warning.",
        what_would_change_my_mind=[],
        notes_for_tracking="Synthetic.",
    )


def test_skip_match_when_odds_are_incomplete_or_low_confidence() -> None:
    assert should_skip_for_odds(_odds(complete=False)) is not None
    assert should_skip_for_odds(_odds(confidence=0.4)) is not None
    assert should_skip_for_odds(_odds(confidence=0.8)) is None


def test_finished_match_is_skipped_by_default() -> None:
    match = _match().model_copy(update={"kickoff_time_utc": "2026-05-09T10:00:00+00:00"})
    slate = filter_slate_matches(_slate_with([match]))
    assert slate.matches == []
    assert slate.excluded_matches[0].kickoff_status == "finished"


def test_upcoming_match_is_included() -> None:
    match = _match().model_copy(update={"kickoff_time_utc": "2026-05-09T18:00:00+00:00"})
    slate = filter_slate_matches(_slate_with([match]))
    assert len(slate.matches) == 1
    assert slate.matches[0].kickoff_status == "upcoming"


def test_unknown_time_but_source_says_ft_is_skipped() -> None:
    match = _match().model_copy(update={"kickoff_time_utc": None, "kickoff_status": "unknown", "notes": "FT 2-1 final"})
    slate = filter_slate_matches(_slate_with([match]))
    assert slate.matches == []
    assert slate.excluded_matches[0].kickoff_status == "finished"


def test_unknown_kickoff_skipped_by_default() -> None:
    match = _match().model_copy(update={"kickoff_time_utc": None, "kickoff_status": "upcoming", "notes": "Teams listed."})
    slate = filter_slate_matches(_slate_with([match]))
    assert slate.matches == []
    assert slate.excluded_matches[0].kickoff_status == "unknown"
    assert "unknown" in (slate.excluded_matches[0].exclude_reason or "").lower()


def test_allow_unknown_kickoff_includes_unknown() -> None:
    match = _match().model_copy(update={"kickoff_time_utc": None, "kickoff_status": "upcoming", "notes": "Teams listed."})
    slate = filter_slate_matches(_slate_with([match]), allow_unknown_kickoff=True)
    assert len(slate.matches) == 1
    assert slate.matches[0].kickoff_status == "unknown"


def test_finished_source_note_with_scoreline_is_skipped() -> None:
    match = _match().model_copy(update={"kickoff_time_utc": None, "kickoff_status": "upcoming", "notes": "shown as FT 2-1"})
    slate = filter_slate_matches(_slate_with([match]))
    assert slate.matches == []
    assert slate.excluded_matches[0].kickoff_status == "finished"


def test_include_finished_keeps_finished_for_backtesting() -> None:
    match = _match().model_copy(update={"kickoff_time_utc": "2026-05-09T10:00:00+00:00"})
    slate = filter_slate_matches(_slate_with([match]), include_finished=True)
    assert len(slate.matches) == 1
    assert slate.matches[0].kickoff_status == "finished"


def test_daily_run_dry_run_does_not_call_openai(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=5,
            dry_run=True,
            research_only=False,
            handicap_only=False,
            skip_existing=True,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
        )
    )
    assert result.matches_found == 0
    assert "no odds, research, scan, or handicap API calls" in " ".join(result.warnings)


def test_daily_run_does_not_call_odds_for_finished_match(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    finished = _match().model_copy(
        update={
            "kickoff_time_utc": "2026-05-09T10:00:00+00:00",
            "kickoff_status": "finished",
            "exclude_reason": "Fixture is already finished.",
        }
    )

    def fake_find_web_slate(*args, **kwargs):
        return _slate_with([finished]), False

    def fail_research_match_packet(*args, **kwargs):
        raise AssertionError("match-packet research should not be called for finished matches")

    monkeypatch.setattr("app.daily_runner.find_web_slate", fake_find_web_slate)
    monkeypatch.setattr("app.daily_runner.research_match_packet", fail_research_match_packet)
    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=5,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=True,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
        )
    )
    assert result.matches_skipped == 1
    assert result.matches_researched == 0


def test_cost_estimator_scan_first_counts() -> None:
    estimate = estimate_daily_cost(20, "scan-first", 5)
    assert estimate.scan_calls == 20
    assert estimate.match_packet_calls == 5
    assert estimate.handicap_calls == 5
    assert estimate.odds_check_calls == 20
    assert estimate.estimated_api_calls == 50


def test_daily_run_scan_first_only_handicaps_shortlisted(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    first = _match()
    second = _match().model_copy(
        update={"match_name": "Second FC vs Third FC", "home_team": "Second FC", "away_team": "Third FC"}
    )

    monkeypatch.setattr("app.daily_runner.find_web_slate", lambda *args, **kwargs: (_slate_with([first, second]), False))
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(), False))
    monkeypatch.setattr(
        "app.daily_runner.scan_match",
        lambda match, *args, **kwargs: (_scan(match, shortlist=match.match_name == first.match_name), False),
    )
    monkeypatch.setattr("app.daily_runner.research_match_packet", lambda *args, **kwargs: (_packet(), False))

    handicap_calls = []

    def fake_handicap(*args, **kwargs):
        handicap_calls.append(args)
        return _output()

    monkeypatch.setattr("app.daily_runner.handicap_match", fake_handicap)

    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=5,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=False,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
            mode="scan-first",
            max_full_handicaps=5,
        )
    )
    assert len(handicap_calls) == 1
    assert result.matches_handicapped == 1
    assert len(result.scan_shortlist) == 1
    assert any(item["final_processing_status"] == "scanned_not_shortlisted" for item in result.skipped)


def test_daily_run_max_full_handicaps_cap_is_respected(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    matches = [
        _match().model_copy(update={"match_name": f"Home {index} vs Away {index}"})
        for index in range(3)
    ]
    monkeypatch.setattr("app.daily_runner.find_web_slate", lambda *args, **kwargs: (_slate_with(matches), False))
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(), False))
    monkeypatch.setattr("app.daily_runner.scan_match", lambda match, *args, **kwargs: (_scan(match), False))
    monkeypatch.setattr("app.daily_runner.research_match_packet", lambda *args, **kwargs: (_packet(), False))

    handicap_calls = []
    monkeypatch.setattr("app.daily_runner.handicap_match", lambda *args, **kwargs: handicap_calls.append(args) or _output())

    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=5,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=False,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
            mode="scan-first",
            max_full_handicaps=2,
        )
    )
    assert len(handicap_calls) == 2
    assert result.full_handicaps_planned == 2


def test_daily_run_odds_first_skips_before_scan(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("app.daily_runner.find_web_slate", lambda *args, **kwargs: (_slate_with([_match()]), False))
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(complete=False), False))
    monkeypatch.setattr(
        "app.daily_runner.scan_match",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("scan should not run without complete odds")),
    )
    monkeypatch.setattr(
        "app.daily_runner.handicap_match",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("handicap should not run without complete odds")),
    )

    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=1,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=False,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
            mode="scan-first",
        )
    )
    assert result.odds_checked == 1
    assert result.scanned == 0
    assert result.matches_handicapped == 0
    assert result.final_statuses[0]["final_processing_status"] == "skipped_missing_odds"


def test_daily_run_does_not_scan_missing_odds(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("app.daily_runner.find_web_slate", lambda *args, **kwargs: (_slate_with([_match()]), False))
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(complete=False), False))
    monkeypatch.setattr(
        "app.daily_runner.scan_match",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("scan should not run")),
    )
    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=1,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=False,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
            mode="scan-first",
        )
    )
    assert result.scanned == 0
    assert result.skipped_missing_or_low_confidence_odds == 1


def test_no_duplicate_final_statuses(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    first = _match()
    second = _match().model_copy(update={"match_name": "Second FC vs Third FC"})
    monkeypatch.setattr("app.daily_runner.find_web_slate", lambda *args, **kwargs: (_slate_with([first, second]), False))
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(complete=False), False))
    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=2,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=False,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
            mode="scan-first",
        )
    )
    names = [item["match_name"] for item in result.final_statuses]
    assert len(names) == len(set(names)) == 2


def test_summary_counts_reconcile(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    finished = _match().model_copy(update={"match_name": "Done FC vs Old FC", "kickoff_status": "finished"})
    upcoming = _match()

    def fake_find_web_slate(*args, **kwargs):
        slate = _slate_with([upcoming])
        slate.excluded_matches = [finished]
        return slate, False

    monkeypatch.setattr("app.daily_runner.find_web_slate", fake_find_web_slate)
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(complete=False), False))
    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=2,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=False,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
            mode="scan-first",
        )
    )
    terminal_count = len(result.final_statuses)
    assert result.total_found == 2
    assert terminal_count == result.total_found
    assert result.skipped_finished_live == 1
    assert result.skipped_missing_or_low_confidence_odds == 1


def test_daily_run_prediction_cache_reuse_avoids_duplicate_handicap(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("app.daily_runner.find_web_slate", lambda *args, **kwargs: (_slate_with([_match()]), False))
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(), False))
    monkeypatch.setattr("app.daily_runner.research_match_packet", lambda *args, **kwargs: (_packet(), True))
    monkeypatch.setattr("app.daily_runner._already_processed", lambda *args, **kwargs: False)

    handicap_calls = []
    monkeypatch.setattr("app.daily_runner.handicap_match", lambda *args, **kwargs: handicap_calls.append(args) or _output())

    options = DailyRunOptions(
        slate_date="2026-05-09",
        leagues="core",
        max_matches=1,
        dry_run=False,
        research_only=False,
        handicap_only=False,
        skip_existing=True,
        min_edge=0.025,
        min_ev=0.01,
        min_confidence=0.5,
        require_confirmed_odds=True,
        mode="direct",
    )
    run_daily_slate(options)
    second = run_daily_slate(options)
    assert len(handicap_calls) == 1
    assert second.cached_calls >= 1


def test_daily_run_missing_odds_skips_before_handicap(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("app.daily_runner.find_web_slate", lambda *args, **kwargs: (_slate_with([_match()]), False))
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(), False))
    monkeypatch.setattr("app.daily_runner.research_match_packet", lambda *args, **kwargs: (_packet(complete=False), False))
    monkeypatch.setattr(
        "app.daily_runner.handicap_match",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("handicap should not run")),
    )

    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=1,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=False,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
            mode="direct",
        )
    )
    assert result.matches_handicapped == 0
    assert any("Missing complete" in item["reason"] for item in result.skipped)


def test_daily_run_low_odds_confidence_skips_before_handicap(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("app.daily_runner.find_web_slate", lambda *args, **kwargs: (_slate_with([_match()]), False))
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(), False))
    monkeypatch.setattr("app.daily_runner.research_match_packet", lambda *args, **kwargs: (_packet(odds_confidence=0.4), False))
    monkeypatch.setattr(
        "app.daily_runner.handicap_match",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("handicap should not run")),
    )

    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=1,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=False,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
            mode="direct",
        )
    )
    assert result.matches_handicapped == 0
    assert any("Odds confidence" in item["reason"] for item in result.skipped)


def test_daily_run_low_preliminary_odds_confidence_skips_before_scan(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("app.daily_runner.find_web_slate", lambda *args, **kwargs: (_slate_with([_match()]), False))
    monkeypatch.setattr("app.daily_runner.check_match_odds", lambda match, *args, **kwargs: (_odds(confidence=0.4), False))
    monkeypatch.setattr(
        "app.daily_runner.scan_match",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("scan should not run with low odds confidence")),
    )
    monkeypatch.setattr(
        "app.daily_runner.handicap_match",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("handicap should not run with low odds confidence")),
    )
    result = run_daily_slate(
        DailyRunOptions(
            slate_date="2026-05-09",
            leagues="core",
            max_matches=1,
            dry_run=False,
            research_only=False,
            handicap_only=False,
            skip_existing=False,
            min_edge=0.025,
            min_ev=0.01,
            min_confidence=0.5,
            require_confirmed_odds=True,
            mode="scan-first",
        )
    )
    assert result.scanned == 0
    assert result.matches_handicapped == 0
    assert result.final_statuses[0]["final_processing_status"] == "skipped_low_odds_confidence"


def test_bet_logging_thresholds(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    rejection = bet_rejection_reason(
        _output(),
        _odds(),
        _match(),
        research_confidence=0.7,
        thresholds=BetThresholds(min_edge=0.025, min_ev=0.01, min_confidence=0.5),
    )
    assert rejection is None
    log_recommended_bet(
        _output(),
        _odds(),
        _match(),
        slate_date="2026-05-09",
        research_confidence=0.7,
        fixture_confidence=0.9,
        dossier_path="data/dossiers/test.md",
        prediction_row_id="row-1",
    )
    rows = read_bets(include_all=True)
    assert len(rows) == 1
    assert rows[0]["bet_side"] == "home"


def test_export_slate_report_creates_markdown(monkeypatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    slates_dir = data_dir / "slates"
    slates_dir.mkdir(parents=True)
    run_path = slates_dir / "run-20260509-120000.json"
    run_path.write_text(
        json.dumps(
            {
                "slate_date": "2026-05-09",
                "slate_path": "data/slates/slate.json",
                "matches_found": 1,
                "matches_skipped": 0,
                "matches_researched": 1,
                "matches_handicapped": 1,
                "no_bets": 1,
                "recommended_bets": 0,
                "warnings": ["Synthetic warning."],
                "skipped": [],
                "no_bet_predictions": [{"match_name": "Home FC vs Away FC", "reason": "No EV."}],
                "recommended_bet_rows": [],
                "failures": [],
                "errors_path": "",
            }
        ),
        encoding="utf-8",
    )
    report = export_slate_report(run_path)
    assert report.exists()
    assert "Daily Slate Report" in report.read_text(encoding="utf-8")


def test_show_bets_reads_bets_csv(monkeypatch, tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    data_dir.mkdir(parents=True)
    with (data_dir / "bets.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=BET_FIELDS)
        writer.writeheader()
        row = {field: "" for field in BET_FIELDS}
        row.update(
            {
                "date": "2026-05-09",
                "match_name": "Home FC vs Away FC",
                "league": "England Premier League",
                "bet_side": "home",
                "listed_odds": "150",
                "ev": "0.05",
                "confidence": "0.62",
                "status": "pending",
            }
        )
        writer.writerow(row)
    result = CliRunner().invoke(app, ["show-bets"])
    assert result.exit_code == 0
    assert "Home FC vs Away FC" in result.output
