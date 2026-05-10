from __future__ import annotations

from typing import Literal

from openai import OpenAI

from app.config import get_settings
from app.odds import (
    break_even_probability_from_american,
    ev_per_unit_stake_american,
    fair_american_from_probability,
)
from app.schemas import HandicapOutput, MarketOdds, MarketProbabilities, PriceMath, REQUIRED_FEATURE_CATEGORIES


Side = Literal["home", "draw", "away"]


def _set_price_field(output: HandicapOutput, side: Side, listed_odds: float) -> None:
    fair_probability = getattr(output.fair_probabilities, side)
    setattr(output.price_math, f"listed_break_even_{side}", break_even_probability_from_american(listed_odds))
    setattr(output.price_math, f"fair_american_{side}", fair_american_from_probability(fair_probability))
    setattr(output.price_math, f"ev_{side}_at_listed_odds", ev_per_unit_stake_american(fair_probability, listed_odds))


def _best_ev_side(output: HandicapOutput) -> tuple[Side, float]:
    evs: dict[Side, float] = {
        "home": output.price_math.ev_home_at_listed_odds,
        "draw": output.price_math.ev_draw_at_listed_odds,
        "away": output.price_math.ev_away_at_listed_odds,
    }
    return max(evs.items(), key=lambda item: item[1])


def _apply_ev_based_recommendation(output: HandicapOutput) -> None:
    side, ev = _best_ev_side(output)
    if ev <= 0.0:
        output.recommended_bet = "no bet"
        output.bet_size = "none"
        output.price_math.minimum_acceptable_odds_for_recommended_side = None
        return

    side_label = {
        "home": output.home_team,
        "draw": "draw",
        "away": output.away_team,
    }[side]
    output.recommended_bet = f"{side_label} ({side}) at listed odds"
    output.price_math.minimum_acceptable_odds_for_recommended_side = getattr(output.price_math, f"fair_american_{side}")

    if ev < 0.02 or output.confidence < 0.55:
        output.bet_size = "small"
    elif ev < 0.05 or output.confidence < 0.75:
        output.bet_size = "medium"
    else:
        output.bet_size = "large"


def apply_price_math(output: HandicapOutput, market_odds: MarketOdds) -> HandicapOutput:
    output.price_math = PriceMath(
        listed_break_even_home=0.0,
        listed_break_even_draw=0.0,
        listed_break_even_away=0.0,
        fair_american_home=0.0,
        fair_american_draw=0.0,
        fair_american_away=0.0,
        ev_home_at_listed_odds=0.0,
        ev_draw_at_listed_odds=0.0,
        ev_away_at_listed_odds=0.0,
        minimum_acceptable_odds_for_recommended_side=None,
    )
    _set_price_field(output, "home", market_odds.home_american)
    _set_price_field(output, "draw", market_odds.draw_american)
    _set_price_field(output, "away", market_odds.away_american)
    _apply_ev_based_recommendation(output)
    return output


def _read_prompt_file(name: str) -> str:
    settings = get_settings()
    path = settings.prompts_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def _instructions() -> str:
    system_prompt = _read_prompt_file("handicapper_system.txt")
    constitution = _read_prompt_file("tino_constitution.txt")
    return (
        f"{system_prompt}\n\n{constitution}\n\n"
        "Return valid structured data only.\n"
        "Always complete the full feature_checklist with exactly these categories, one item per category: "
        f"{', '.join(REQUIRED_FEATURE_CATEGORIES)}.\n"
        "Do not ignore a category because the dossier is thin; if evidence is missing, set probability_impact "
        "near 0 and confidence low.\n"
        "Evaluate player-by-player impact for key likely starters and important bench players.\n"
        "Start from the provided market no-vig probabilities, shrink large edges in liquid markets, separate "
        "mean edge from variance, check double-counting, and explain what moved probability compared to market.\n"
        "Use league_liquidity_level as elite/high/medium/low/unknown. Treat elite and high liquidity markets as "
        "very strong priors. Shrink less in medium/low liquidity only when research and odds confidence are strong. "
        "Never bet if odds confidence or research confidence is low. If odds are public-web-derived, lower "
        "confidence unless multiple reliable sources agree.\n"
        "Compute listed break-even probability, fair American odds, and EV at listed odds for every side in "
        "price_math. The final recommendation must be based on actual positive EV at the listed odds, not "
        "no-vig market edge alone."
    )


def _assert_market_echo(output: HandicapOutput, market_no_vig: MarketProbabilities) -> None:
    expected = market_no_vig.as_dict()
    actual = output.market_no_vig.as_dict()
    for side in ("home", "draw", "away"):
        if abs(actual[side] - expected[side]) > 0.0005:
            raise ValueError(
                "The model did not return the exact provided market_no_vig probabilities. "
                f"{side}: expected {expected[side]:.6f}, got {actual[side]:.6f}."
            )


def handicap_match(
    match_packet: str,
    market_no_vig: MarketProbabilities,
    market_odds: MarketOdds | None = None,
    model_override: str | None = None,
) -> HandicapOutput:
    settings = get_settings()
    api_key = settings.require_openai_api_key()
    client = OpenAI(api_key=api_key)

    user_content = (
        f"{match_packet}\n\n"
        "The market_no_vig field in your output must exactly match these values:\n"
        f"home={market_no_vig.home:.6f}, draw={market_no_vig.draw:.6f}, away={market_no_vig.away:.6f}\n"
        "Do not recommend any side unless its EV at the listed odds is positive."
    )

    try:
        response = client.responses.parse(
            model=model_override or settings.openai_model_handicap,
            instructions=_instructions(),
            input=user_content,
            text_format=HandicapOutput,
        )
        output = response.output_parsed
    except AttributeError:
        completion = client.beta.chat.completions.parse(
            model=model_override or settings.openai_model_handicap,
            messages=[
                {"role": "system", "content": _instructions()},
                {"role": "user", "content": user_content},
            ],
            response_format=HandicapOutput,
        )
        output = completion.choices[0].message.parsed

    if output is None:
        raise RuntimeError("OpenAI returned no parsed HandicapOutput.")

    _assert_market_echo(output, market_no_vig)
    if market_odds is not None:
        apply_price_math(output, market_odds)
    return output
