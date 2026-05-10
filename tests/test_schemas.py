from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.grader import brier_score_3way
from app.handicapper import apply_price_math
from app.schemas import (
    HandicapOutput,
    MatchPacketResearch,
    MarketOdds,
    REQUIRED_FEATURE_CATEGORIES,
    ResearchDossier,
    ScanDecision,
    WebOddsSnapshot,
    WebSlate,
)


def valid_output_payload() -> dict:
    feature_checklist = [
        {
            "category": category,
            "edge_side": "none",
            "probability_impact": 0.0,
            "confidence": 0.25,
            "explanation": f"No strong evidence for {category} in this test payload.",
        }
        for category in REQUIRED_FEATURE_CATEGORIES
    ]
    return {
        "match_name": "Home FC vs Away FC",
        "home_team": "Home FC",
        "away_team": "Away FC",
        "market_no_vig": {"home": 0.4, "draw": 0.28, "away": 0.32},
        "fair_probabilities": {"home": 0.42, "draw": 0.27, "away": 0.31},
        "edge_home": 0.02,
        "edge_draw": -0.01,
        "edge_away": -0.01,
        "player_impacts": [
            {
                "player": "Home Midfielder",
                "team": "Home FC",
                "expected_status": "starter",
                "role": "press-resistant central midfielder",
                "recent_form": "good",
                "fitness_minutes_risk": 0.1,
                "role_importance": 0.8,
                "matchup_relevance": 0.7,
                "positive_impact": "Helps Home FC play through pressure.",
                "risk_or_downgrade": "Could be overrun if isolated.",
            }
        ],
        "feature_checklist": feature_checklist,
        "price_math": {
            "listed_break_even_home": 0.4,
            "listed_break_even_draw": 0.2597402597,
            "listed_break_even_away": 0.3846153846,
            "fair_american_home": 138.0952380952,
            "fair_american_draw": 270.3703703704,
            "fair_american_away": 222.5806451613,
            "ev_home_at_listed_odds": 0.05,
            "ev_draw_at_listed_odds": 0.0395,
            "ev_away_at_listed_odds": -0.194,
            "minimum_acceptable_odds_for_recommended_side": 138.0952380952,
        },
        "recommended_bet": "home",
        "bet_size": "small",
        "confidence": 0.61,
        "variance_level": "medium",
        "main_drivers": [
            {
                "feature": "Home midfield press resistance",
                "side_helped": "home",
                "probability_impact": 0.02,
                "confidence": 0.6,
                "explanation": "Dossier suggests this helps Home FC handle Away FC pressure.",
            }
        ],
        "anti_thesis": ["Away FC transition chances could punish aggressive buildup."],
        "double_counting_warning": "Do not count press resistance twice with possession control.",
        "what_would_change_my_mind": ["Confirmed Home FC striker absence."],
        "notes_for_tracking": "Manual test case.",
    }


def test_handicap_output_accepts_valid_payload() -> None:
    output = HandicapOutput(**valid_output_payload())
    assert output.fair_probabilities.home == pytest.approx(0.42)
    assert output.edge_home == pytest.approx(0.02)
    assert len(output.feature_checklist) == len(REQUIRED_FEATURE_CATEGORIES)
    assert output.player_impacts[0].player == "Home Midfielder"


def test_feature_checklist_requires_all_categories() -> None:
    payload = valid_output_payload()
    payload["feature_checklist"] = payload["feature_checklist"][:-1]
    with pytest.raises(ValidationError):
        HandicapOutput(**payload)


def test_handicap_output_rejects_bad_probability_sum() -> None:
    payload = valid_output_payload()
    payload["fair_probabilities"] = {"home": 0.7, "draw": 0.2, "away": 0.2}
    with pytest.raises(ValidationError):
        HandicapOutput(**payload)


def test_brier_score_basics() -> None:
    perfect = brier_score_3way({"home": 1.0, "draw": 0.0, "away": 0.0}, "home")
    wrong = brier_score_3way({"home": 0.0, "draw": 1.0, "away": 0.0}, "home")
    assert perfect == pytest.approx(0.0)
    assert wrong == pytest.approx(2.0)


def test_apply_price_math_recommends_best_positive_ev() -> None:
    payload = valid_output_payload()
    payload["recommended_bet"] = "away"
    output = HandicapOutput(**payload)
    enriched = apply_price_math(
        output,
        MarketOdds(home_american=150, draw_american=285, away_american=160),
    )
    assert enriched.price_math.ev_home_at_listed_odds == pytest.approx(0.05)
    assert enriched.recommended_bet == "Home FC (home) at listed odds"
    assert enriched.price_math.minimum_acceptable_odds_for_recommended_side == pytest.approx(138.0952380952)


def test_research_dossier_schema_validates() -> None:
    dossier = ResearchDossier(
        match_name="Home FC vs Away FC",
        home_team="Home FC",
        away_team="Away FC",
        competition="Test League",
        match_date="2026-05-09",
        market_odds={"home_american": 150, "draw_american": 285, "away_american": 160},
        market_no_vig={"home": 0.383, "draw": 0.2487, "away": 0.3683},
        source_summaries=[
            {
                "title": "Team news",
                "url": "https://example.com/team-news",
                "date": "2026-05-09",
                "source_quality_score": 0.8,
                "recency_score": 0.9,
                "summary": "Example source summary.",
            }
        ],
        source_warnings=["No official lineup source in synthetic test."],
        lineup_confidence=0.55,
        injury_confidence=0.7,
        research_confidence=0.62,
        confirmed_or_probable_lineups="Likely lineups unknown in this test.",
        injuries_suspensions="No confirmed absences in this test.",
        team_motivation="Both teams have normal motivation.",
        recent_form="Mixed recent form.",
        tactical_notes="Home wants possession; away wants transitions.",
        set_piece_notes="No clear set-piece edge.",
        pressing_notes="Away may press selectively.",
        transition_notes="Away transition risk is the main concern.",
        bench_notes="Bench impact unknown.",
        manager_coaching_notes="No coaching disruption noted.",
        uncertainty_flags=["Lineups are not confirmed."],
        raw_research_notes="Synthetic test dossier.",
    )
    assert dossier.market_odds.home_american == pytest.approx(150)
    assert dossier.source_summaries[0].url == "https://example.com/team-news"
    assert dossier.source_summaries[0].source_quality_score == pytest.approx(0.8)
    assert dossier.lineup_confidence == pytest.approx(0.55)


def test_web_slate_schema_validates() -> None:
    slate = WebSlate(
        slate_date="2026-05-09",
        generated_at_utc="2026-05-09T12:00:00+00:00",
        current_time_utc="2026-05-09T12:00:00+00:00",
        leagues_requested=["England Premier League"],
        matches=[
            {
                "match_name": "Home FC vs Away FC",
                "home_team": "Home FC",
                "away_team": "Away FC",
                "league": "England Premier League",
                "country": "England",
                "kickoff_time_local": "2026-05-09 15:00",
                "kickoff_time_utc": "2026-05-09T14:00:00+00:00",
                "fixture_status": "scheduled",
                "kickoff_status": "upcoming",
                "source_urls": ["https://example.com/fixture"],
                "fixture_confidence": 0.9,
                "notes": "Synthetic fixture.",
            }
        ],
        slate_confidence=0.8,
        warnings=[],
    )
    assert slate.matches[0].fixture_status == "scheduled"


def test_web_odds_snapshot_schema_validates() -> None:
    snapshot = WebOddsSnapshot(
        match_name="Home FC vs Away FC",
        home_team="Home FC",
        away_team="Away FC",
        league="England Premier League",
        odds_timestamp_utc="2026-05-09T12:00:00+00:00",
        home_american=150,
        draw_american=285,
        away_american=160,
        odds_format_original="american",
        source_urls=["https://example.com/odds"],
        bookmaker_or_site="Example Odds",
        odds_confidence=0.75,
        odds_recency_score=0.8,
        warnings=[],
        all_found_prices_json="{}",
    )
    assert snapshot.has_complete_1x2()


def test_match_packet_research_schema_validates() -> None:
    packet = MatchPacketResearch(
        match_name="Home FC vs Away FC",
        home_team="Home FC",
        away_team="Away FC",
        league="England Premier League",
        kickoff_time_utc="2026-05-09T20:00:00+00:00",
        fixture_confidence=0.9,
        odds={
            "home_american": 150,
            "draw_american": 285,
            "away_american": 160,
            "odds_format_original": "american",
            "bookmaker_or_site": "Example Odds",
            "odds_confidence": 0.75,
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
            "research_confidence": 0.65,
            "source_warnings": [],
            "uncertainty_flags": ["Lineups unconfirmed."],
        },
        skip_recommendation={"should_skip": False, "reason": ""},
    )
    assert packet.odds.has_complete_1x2()
    assert packet.research.research_confidence == pytest.approx(0.65)


def test_scan_decision_schema_validates() -> None:
    decision = ScanDecision(
        match_name="Home FC vs Away FC",
        home_team="Home FC",
        away_team="Away FC",
        league="England Premier League",
        should_full_handicap=True,
        reason="Enough data and a possible small price disagreement.",
        data_quality="medium",
        possible_edge_side="home",
        estimated_edge_band="small",
        confidence=0.55,
        warnings=[],
    )
    assert decision.is_shortlisted()
