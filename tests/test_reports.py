from __future__ import annotations

import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from app.logger import PREDICTION_FIELDS
from app.main import app
from app.reports import latest_prediction_row, render_prediction_markdown
from app.schemas import REQUIRED_FEATURE_CATEGORIES


def _sample_prediction_row() -> dict[str, str]:
    player_impacts = [
        {
            "player": "Home Midfielder",
            "team": "Home FC",
            "expected_status": "starter",
            "role": "press-resistant midfielder",
            "recent_form": "good",
            "fitness_minutes_risk": 0.1,
            "role_importance": 0.8,
            "matchup_relevance": 0.7,
            "positive_impact": "Helps play through pressure.",
            "risk_or_downgrade": "Can be isolated defensively.",
        }
    ]
    feature_checklist = [
        {
            "category": category,
            "edge_side": "none",
            "probability_impact": 0.0,
            "confidence": 0.25,
            "explanation": f"Synthetic explanation for {category}.",
        }
        for category in REQUIRED_FEATURE_CATEGORIES
    ]
    price_math = {
        "listed_break_even_home": 0.4,
        "listed_break_even_draw": 0.25,
        "listed_break_even_away": 0.3846,
        "fair_american_home": 138.1,
        "fair_american_draw": 270.4,
        "fair_american_away": 222.6,
        "ev_home_at_listed_odds": 0.05,
        "ev_draw_at_listed_odds": 0.04,
        "ev_away_at_listed_odds": -0.19,
        "minimum_acceptable_odds_for_recommended_side": 138.1,
    }
    row = {field: "" for field in PREDICTION_FIELDS}
    row.update(
        {
            "timestamp_utc": "2026-05-09T20:00:00+00:00",
            "match_name": "Home FC vs Away FC",
            "home_team": "Home FC",
            "away_team": "Away FC",
            "home_odds": "150",
            "draw_odds": "300",
            "away_odds": "160",
            "market_home": "0.4",
            "market_draw": "0.28",
            "market_away": "0.32",
            "fair_home": "0.42",
            "fair_draw": "0.27",
            "fair_away": "0.31",
            "edge_home": "0.02",
            "edge_draw": "-0.01",
            "edge_away": "-0.01",
            "listed_break_even_home": "0.4",
            "listed_break_even_draw": "0.25",
            "listed_break_even_away": "0.3846",
            "fair_american_home": "138.1",
            "fair_american_draw": "270.4",
            "fair_american_away": "222.6",
            "ev_home_at_listed_odds": "0.05",
            "ev_draw_at_listed_odds": "0.04",
            "ev_away_at_listed_odds": "-0.19",
            "minimum_acceptable_odds_for_recommended_side": "138.1",
            "recommended_bet": "Home FC (home) at listed odds",
            "bet_size": "small",
            "confidence": "0.61",
            "variance_level": "medium",
            "main_drivers_json": json.dumps(
                [
                    {
                        "feature": "Press resistance",
                        "side_helped": "home",
                        "probability_impact": 0.02,
                        "confidence": 0.6,
                        "explanation": "Home FC can play through pressure.",
                    }
                ]
            ),
            "anti_thesis_json": json.dumps(["Away FC transition chances could punish buildup."]),
            "double_counting_warning": "Do not double-count press resistance and possession.",
            "what_would_change_my_mind_json": json.dumps(["Confirmed Home FC striker absence."]),
            "player_impacts_json": json.dumps(player_impacts),
            "feature_checklist_json": json.dumps(feature_checklist),
            "price_math_json": json.dumps(price_math),
            "notes_for_tracking": "Synthetic report test.",
            "dossier_path": "data/dossiers/home-fc-vs-away-fc.md",
        }
    )
    return row


def _write_predictions_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        writer.writerow(_sample_prediction_row())


def test_render_latest_prediction_markdown(tmp_path: Path) -> None:
    csv_path = tmp_path / "predictions.csv"
    _write_predictions_csv(csv_path)
    row = latest_prediction_row(csv_path)
    markdown = render_prediction_markdown(row)
    assert "Market vs Fair vs Listed Break-even vs EV" in markdown
    assert "Player Cards" in markdown
    assert "Feature Checklist" in markdown
    assert "Home FC (home) at listed odds" in markdown


def test_show_latest_and_export_latest_report_commands(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    _write_predictions_csv(data_dir / "predictions.csv")
    monkeypatch.setenv("DATA_DIR", str(data_dir))

    runner = CliRunner()
    show_result = runner.invoke(app, ["show-latest"])
    assert show_result.exit_code == 0
    assert "Prediction Report" in show_result.output
    assert "Home FC vs Away FC" in show_result.output

    export_result = runner.invoke(app, ["export-latest-report"])
    assert export_result.exit_code == 0
    reports = list((data_dir / "reports").glob("*.md"))
    assert len(reports) == 1
    assert "Dossier Path" in reports[0].read_text(encoding="utf-8")
