from __future__ import annotations

from fractions import Fraction


def american_to_decimal(odds: int | float) -> float:
    value = float(odds)
    if value == 0:
        raise ValueError("American odds cannot be 0.")
    if value > 0:
        return 1.0 + (value / 100.0)
    return 1.0 + (100.0 / abs(value))


def decimal_to_american(decimal_odds: int | float) -> float:
    value = float(decimal_odds)
    if value <= 1.0:
        raise ValueError("Decimal odds must be greater than 1.0.")
    if value >= 2.0:
        return (value - 1.0) * 100.0
    return -100.0 / (value - 1.0)


def fractional_to_decimal(fractional_odds: str) -> float:
    value = fractional_odds.strip()
    if "/" not in value:
        raise ValueError("Fractional odds must look like '5/2'.")
    fraction = Fraction(value)
    if fraction <= 0:
        raise ValueError("Fractional odds must be positive.")
    return 1.0 + float(fraction)


def fractional_to_american(fractional_odds: str) -> float:
    return decimal_to_american(fractional_to_decimal(fractional_odds))


def odds_to_american(value: int | float | str, fmt: str = "american") -> float:
    normalized = fmt.strip().lower()
    if normalized in {"american", "us", "moneyline"}:
        return float(value)
    if normalized in {"decimal", "eu"}:
        return decimal_to_american(float(value))
    if normalized in {"fractional", "fraction"}:
        return fractional_to_american(str(value))
    raise ValueError(f"Unsupported odds format: {fmt}")


def break_even_probability_from_american(odds: int | float) -> float:
    value = float(odds)
    if value == 0:
        raise ValueError("American odds cannot be 0.")
    if value > 0:
        return 100.0 / (value + 100.0)
    return abs(value) / (abs(value) + 100.0)


def implied_probability_from_american(odds: int | float) -> float:
    return break_even_probability_from_american(odds)


def fair_american_from_probability(probability: float) -> float:
    value = float(probability)
    if value <= 0.0 or value >= 1.0:
        raise ValueError("Probability must be strictly between 0 and 1 to convert to American odds.")
    if value == 0.5:
        return 100.0
    if value < 0.5:
        return ((1.0 - value) / value) * 100.0
    return -(value / (1.0 - value)) * 100.0


def ev_per_unit_stake_american(win_probability: float, odds: int | float) -> float:
    probability = float(win_probability)
    if probability < 0.0 or probability > 1.0:
        raise ValueError("Win probability must be between 0 and 1.")
    return (probability * american_to_decimal(odds)) - 1.0


def normalize_no_vig(probs: dict[str, float]) -> dict[str, float]:
    if not probs:
        raise ValueError("Cannot normalize an empty probability mapping.")
    total = sum(probs.values())
    if total <= 0:
        raise ValueError("Probability total must be greater than 0.")
    return {key: value / total for key, value in probs.items()}


def three_way_no_vig(home: int | float, draw: int | float, away: int | float) -> dict[str, float]:
    raw = {
        "home": implied_probability_from_american(home),
        "draw": implied_probability_from_american(draw),
        "away": implied_probability_from_american(away),
    }
    return normalize_no_vig(raw)
