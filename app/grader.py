from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd

from app.config import get_settings
from app.odds import american_to_decimal

Outcome = Literal["home", "draw", "away"]


def brier_score_3way(predicted_probs: dict[str, float], actual_outcome: Outcome) -> float:
    if actual_outcome not in {"home", "draw", "away"}:
        raise ValueError("actual_outcome must be one of: home, draw, away.")
    return sum(
        (float(predicted_probs.get(side, 0.0)) - (1.0 if side == actual_outcome else 0.0)) ** 2
        for side in ("home", "draw", "away")
    )


def profit_loss_american(
    bet_side: Outcome | str,
    odds: int | float,
    actual_outcome: Outcome,
    stake: float = 1.0,
) -> float:
    if bet_side not in {"home", "draw", "away"}:
        return 0.0
    if bet_side == actual_outcome:
        return stake * (american_to_decimal(odds) - 1.0)
    return -stake


def results_path() -> Path:
    return get_settings().data_dir / "results.csv"


def append_result_stub(
    match_name: str,
    actual_outcome: Outcome,
    closing_odds: dict[str, float] | None = None,
) -> Path:
    path = results_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        fieldnames = ["timestamp_utc", "match_name", "actual_outcome", "closing_odds"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "match_name": match_name,
                "actual_outcome": actual_outcome,
                "closing_odds": json.dumps(closing_odds or {}),
            }
        )
    return path


def latest_prediction_for_match(match_name: str) -> pd.Series:
    path = get_settings().data_dir / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"No predictions file found at {path}.")
    df = pd.read_csv(path)
    matches = df[df["match_name"].str.lower() == match_name.lower()]
    if matches.empty:
        raise LookupError(f"No prediction found for match: {match_name}")
    return matches.iloc[-1]
