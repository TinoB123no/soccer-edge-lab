from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.schemas import HandicapOutput, MarketOdds


PREDICTION_FIELDS = [
    "timestamp_utc",
    "match_name",
    "home_team",
    "away_team",
    "home_odds",
    "draw_odds",
    "away_odds",
    "market_home",
    "market_draw",
    "market_away",
    "fair_home",
    "fair_draw",
    "fair_away",
    "edge_home",
    "edge_draw",
    "edge_away",
    "listed_break_even_home",
    "listed_break_even_draw",
    "listed_break_even_away",
    "fair_american_home",
    "fair_american_draw",
    "fair_american_away",
    "ev_home_at_listed_odds",
    "ev_draw_at_listed_odds",
    "ev_away_at_listed_odds",
    "minimum_acceptable_odds_for_recommended_side",
    "recommended_bet",
    "bet_size",
    "confidence",
    "variance_level",
    "league_liquidity_level",
    "main_drivers_json",
    "anti_thesis_json",
    "double_counting_warning",
    "what_would_change_my_mind_json",
    "player_impacts_json",
    "feature_checklist_json",
    "price_math_json",
    "notes_for_tracking",
    "dossier_path",
]


def predictions_path() -> Path:
    return get_settings().data_dir / "predictions.csv"


def ensure_predictions_csv() -> Path:
    path = predictions_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=PREDICTION_FIELDS).writeheader()
        return path

    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames == PREDICTION_FIELDS:
            return path
        rows = list(reader)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in PREDICTION_FIELDS})
    return path


def log_prediction(output: HandicapOutput, odds: MarketOdds, dossier_path: str | Path) -> Path:
    path = ensure_predictions_csv()
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "match_name": output.match_name,
        "home_team": output.home_team,
        "away_team": output.away_team,
        "home_odds": odds.home_american,
        "draw_odds": odds.draw_american,
        "away_odds": odds.away_american,
        "market_home": output.market_no_vig.home,
        "market_draw": output.market_no_vig.draw,
        "market_away": output.market_no_vig.away,
        "fair_home": output.fair_probabilities.home,
        "fair_draw": output.fair_probabilities.draw,
        "fair_away": output.fair_probabilities.away,
        "edge_home": output.edge_home,
        "edge_draw": output.edge_draw,
        "edge_away": output.edge_away,
        "listed_break_even_home": output.price_math.listed_break_even_home,
        "listed_break_even_draw": output.price_math.listed_break_even_draw,
        "listed_break_even_away": output.price_math.listed_break_even_away,
        "fair_american_home": output.price_math.fair_american_home,
        "fair_american_draw": output.price_math.fair_american_draw,
        "fair_american_away": output.price_math.fair_american_away,
        "ev_home_at_listed_odds": output.price_math.ev_home_at_listed_odds,
        "ev_draw_at_listed_odds": output.price_math.ev_draw_at_listed_odds,
        "ev_away_at_listed_odds": output.price_math.ev_away_at_listed_odds,
        "minimum_acceptable_odds_for_recommended_side": (
            output.price_math.minimum_acceptable_odds_for_recommended_side
            if output.price_math.minimum_acceptable_odds_for_recommended_side is not None
            else ""
        ),
        "recommended_bet": output.recommended_bet,
        "bet_size": output.bet_size,
        "confidence": output.confidence,
        "variance_level": output.variance_level,
        "league_liquidity_level": output.league_liquidity_level,
        "main_drivers_json": json.dumps([driver.model_dump() for driver in output.main_drivers]),
        "anti_thesis_json": json.dumps(output.anti_thesis),
        "double_counting_warning": output.double_counting_warning,
        "what_would_change_my_mind_json": json.dumps(output.what_would_change_my_mind),
        "player_impacts_json": json.dumps([impact.model_dump() for impact in output.player_impacts]),
        "feature_checklist_json": json.dumps([assessment.model_dump() for assessment in output.feature_checklist]),
        "price_math_json": output.price_math.model_dump_json(),
        "notes_for_tracking": output.notes_for_tracking,
        "dossier_path": str(dossier_path),
    }
    with path.open("a", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=PREDICTION_FIELDS).writerow(row)
    return path
