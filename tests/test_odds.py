from __future__ import annotations

import pytest

from app.odds import (
    american_to_decimal,
    break_even_probability_from_american,
    decimal_to_american,
    ev_per_unit_stake_american,
    fair_american_from_probability,
    fractional_to_american,
    implied_probability_from_american,
    normalize_no_vig,
    odds_to_american,
)


def test_american_to_decimal_positive() -> None:
    assert american_to_decimal(150) == pytest.approx(2.5)


def test_american_to_decimal_negative() -> None:
    assert american_to_decimal(-200) == pytest.approx(1.5)


def test_implied_probability_from_american() -> None:
    assert implied_probability_from_american(150) == pytest.approx(0.4)
    assert implied_probability_from_american(-200) == pytest.approx(2 / 3)


def test_break_even_probability_from_american() -> None:
    assert break_even_probability_from_american(150) == pytest.approx(0.4)
    assert break_even_probability_from_american(-150) == pytest.approx(0.6)


def test_fair_american_from_probability() -> None:
    assert fair_american_from_probability(0.4) == pytest.approx(150.0)
    assert fair_american_from_probability(0.5) == pytest.approx(100.0)
    assert fair_american_from_probability(2 / 3) == pytest.approx(-200.0)


def test_fair_american_from_probability_rejects_extremes() -> None:
    with pytest.raises(ValueError):
        fair_american_from_probability(0.0)
    with pytest.raises(ValueError):
        fair_american_from_probability(1.0)


def test_ev_per_unit_stake_american() -> None:
    assert ev_per_unit_stake_american(0.4, 150) == pytest.approx(0.0)
    assert ev_per_unit_stake_american(0.42, 150) == pytest.approx(0.05)
    assert ev_per_unit_stake_american(0.55, -110) == pytest.approx(0.05, abs=0.001)


def test_odds_conversion_to_american_from_common_formats() -> None:
    assert decimal_to_american(2.5) == pytest.approx(150)
    assert decimal_to_american(1.5) == pytest.approx(-200)
    assert fractional_to_american("5/2") == pytest.approx(250)
    assert odds_to_american("+150", "american") == pytest.approx(150)
    assert odds_to_american("2.50", "decimal") == pytest.approx(150)
    assert odds_to_american("3/2", "fractional") == pytest.approx(150)


def test_no_vig_normalization_sums_to_one() -> None:
    raw = {
        "home": implied_probability_from_american(150),
        "draw": implied_probability_from_american(285),
        "away": implied_probability_from_american(160),
    }
    no_vig = normalize_no_vig(raw)
    assert sum(no_vig.values()) == pytest.approx(1.0)
    assert set(no_vig) == {"home", "draw", "away"}
