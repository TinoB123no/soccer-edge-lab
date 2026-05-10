from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from app.config import get_settings
from app.grader import brier_score_3way, profit_loss_american
from app.schemas import HandicapOutput, WebMatchCandidate, WebOddsSnapshot

BET_FIELDS = [
    "timestamp_utc",
    "date",
    "match_name",
    "league",
    "kickoff_utc",
    "home_team",
    "away_team",
    "bet_side",
    "listed_odds",
    "listed_break_even",
    "model_fair_probability",
    "model_fair_american",
    "ev",
    "confidence",
    "variance_level",
    "bet_size",
    "odds_confidence",
    "research_confidence",
    "fixture_confidence",
    "source_urls_json",
    "dossier_path",
    "prediction_row_id",
    "status",
    "result_home_goals",
    "result_away_goals",
    "closing_odds",
    "closing_line_value",
    "profit_loss",
    "notes",
]


@dataclass(frozen=True)
class BetThresholds:
    min_edge: float
    min_ev: float
    min_confidence: float


def bets_path() -> Path:
    return get_settings().data_dir / "bets.csv"


def ensure_bets_csv() -> Path:
    path = bets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=BET_FIELDS).writeheader()
        return path

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames == BET_FIELDS:
            return path
        rows = list(reader)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=BET_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in BET_FIELDS})
    return path


def _best_side(output: HandicapOutput) -> tuple[str, float]:
    evs = {
        "home": output.price_math.ev_home_at_listed_odds,
        "draw": output.price_math.ev_draw_at_listed_odds,
        "away": output.price_math.ev_away_at_listed_odds,
    }
    return max(evs.items(), key=lambda item: item[1])


def _side_values(output: HandicapOutput, odds: WebOddsSnapshot, side: str) -> dict[str, float | None]:
    return {
        "home": {
            "listed_odds": odds.home_american,
            "listed_break_even": output.price_math.listed_break_even_home,
            "fair_probability": output.fair_probabilities.home,
            "fair_american": output.price_math.fair_american_home,
            "edge": output.edge_home,
            "ev": output.price_math.ev_home_at_listed_odds,
        },
        "draw": {
            "listed_odds": odds.draw_american,
            "listed_break_even": output.price_math.listed_break_even_draw,
            "fair_probability": output.fair_probabilities.draw,
            "fair_american": output.price_math.fair_american_draw,
            "edge": output.edge_draw,
            "ev": output.price_math.ev_draw_at_listed_odds,
        },
        "away": {
            "listed_odds": odds.away_american,
            "listed_break_even": output.price_math.listed_break_even_away,
            "fair_probability": output.fair_probabilities.away,
            "fair_american": output.price_math.fair_american_away,
            "edge": output.edge_away,
            "ev": output.price_math.ev_away_at_listed_odds,
        },
    }[side]


def _already_kicked_off(kickoff_utc: str | None) -> bool:
    if not kickoff_utc:
        return False
    try:
        kickoff = datetime.fromisoformat(kickoff_utc.replace("Z", "+00:00"))
    except ValueError:
        return False
    if kickoff.tzinfo is None:
        kickoff = kickoff.replace(tzinfo=timezone.utc)
    return kickoff <= datetime.now(timezone.utc)


def bet_rejection_reason(
    output: HandicapOutput,
    odds: WebOddsSnapshot,
    match: WebMatchCandidate,
    *,
    research_confidence: float,
    thresholds: BetThresholds,
) -> str | None:
    if output.bet_size == "none" or output.recommended_bet.strip().lower() == "no bet":
        return "Recommendation is no bet."
    if not odds.has_complete_1x2():
        return "Incomplete 1X2 odds."
    if odds.odds_confidence < 0.65:
        return f"Odds confidence {odds.odds_confidence:.2f} below 0.65."
    if research_confidence < 0.55:
        return f"Research confidence {research_confidence:.2f} below 0.55."
    if match.fixture_confidence < 0.70:
        return f"Fixture confidence {match.fixture_confidence:.2f} below 0.70."
    if output.confidence < thresholds.min_confidence:
        return f"Model confidence {output.confidence:.2f} below {thresholds.min_confidence:.2f}."
    if _already_kicked_off(match.kickoff_time_utc):
        return "Match has already kicked off."

    side, ev = _best_side(output)
    values = _side_values(output, odds, side)
    if ev < thresholds.min_ev:
        return f"EV {ev:.3f} below {thresholds.min_ev:.3f}."
    if abs(float(values["edge"] or 0.0)) < thresholds.min_edge:
        return f"Edge {float(values['edge'] or 0.0):.3f} below {thresholds.min_edge:.3f}."
    return None


def log_recommended_bet(
    output: HandicapOutput,
    odds: WebOddsSnapshot,
    match: WebMatchCandidate,
    *,
    slate_date: str,
    research_confidence: float,
    fixture_confidence: float,
    dossier_path: str,
    prediction_row_id: str,
    notes: str = "",
) -> Path:
    path = ensure_bets_csv()
    side, _ = _best_side(output)
    values = _side_values(output, odds, side)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "date": slate_date,
        "match_name": match.match_name,
        "league": match.league,
        "kickoff_utc": match.kickoff_time_utc or "",
        "home_team": match.home_team,
        "away_team": match.away_team,
        "bet_side": side,
        "listed_odds": values["listed_odds"],
        "listed_break_even": values["listed_break_even"],
        "model_fair_probability": values["fair_probability"],
        "model_fair_american": values["fair_american"],
        "ev": values["ev"],
        "confidence": output.confidence,
        "variance_level": output.variance_level,
        "bet_size": output.bet_size,
        "odds_confidence": odds.odds_confidence,
        "research_confidence": research_confidence,
        "fixture_confidence": fixture_confidence,
        "source_urls_json": json.dumps(odds.source_urls),
        "dossier_path": dossier_path,
        "prediction_row_id": prediction_row_id,
        "status": "pending",
        "result_home_goals": "",
        "result_away_goals": "",
        "closing_odds": "",
        "closing_line_value": "",
        "profit_loss": "",
        "notes": notes,
    }
    with path.open("a", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=BET_FIELDS).writerow(row)
    return path


def read_bets(*, include_all: bool = False, date: str | None = None, status: str | None = None) -> list[dict[str, str]]:
    path = ensure_bets_csv()
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not include_all and status is None:
        rows = [row for row in rows if row.get("status") == "pending"]
    if status:
        rows = [row for row in rows if row.get("status") == status]
    if date:
        rows = [row for row in rows if row.get("date") == date]
    return rows


def grade_bets_from_results(results_file: Path, *, date: str | None = None) -> dict[str, float]:
    path = ensure_bets_csv()
    with results_file.open(newline="", encoding="utf-8") as file:
        results = {row["match_name"]: row for row in csv.DictReader(file)}
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    graded = 0
    wins = 0
    total_pl = 0.0
    total_ev = 0.0
    briers: list[float] = []
    for row in rows:
        if date and row.get("date") != date:
            continue
        result = results.get(row.get("match_name", ""))
        if not result:
            continue
        actual = result.get("result")
        if actual not in {"home", "draw", "away"}:
            continue
        bet_side = row.get("bet_side", "")
        listed_odds = float(row.get("listed_odds") or 0.0)
        pl = profit_loss_american(bet_side, listed_odds, actual)  # type: ignore[arg-type]
        row["status"] = "won" if pl > 0 else "lost"
        row["result_home_goals"] = result.get("home_goals", "")
        row["result_away_goals"] = result.get("away_goals", "")
        row["profit_loss"] = f"{pl:.6f}"
        total_pl += pl
        total_ev += float(row.get("ev") or 0.0)
        wins += 1 if pl > 0 else 0
        graded += 1
        probability = float(row.get("model_fair_probability") or 0.0)
        probs = {bet_side: probability}
        briers.append(brier_score_3way(probs, actual))  # type: ignore[arg-type]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=BET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "graded": float(graded),
        "profit_loss": total_pl,
        "hit_rate": (wins / graded) if graded else 0.0,
        "average_ev": (total_ev / graded) if graded else 0.0,
        "average_brier": (sum(briers) / len(briers)) if briers else 0.0,
    }
