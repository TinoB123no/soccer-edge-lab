from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


RunMode = Literal["direct", "full", "scan-first"]


@dataclass(frozen=True)
class CostEstimate:
    matches: int
    mode: RunMode
    max_full_handicaps: int
    odds_check_calls: int
    scan_calls: int
    match_packet_calls: int
    handicap_calls: int
    web_search_calls: int
    model_calls: int
    estimated_api_calls: int
    rough_cost_band: Literal["low", "medium", "high"]
    warning: str


def estimate_daily_cost(matches: int, mode: RunMode, max_full_handicaps: int) -> CostEstimate:
    eligible = max(0, matches)
    full_cap = max(0, min(max_full_handicaps, eligible))

    if mode == "scan-first":
        odds_check_calls = eligible
        scan_calls = eligible
        match_packet_calls = full_cap
        handicap_calls = full_cap
    elif mode == "direct":
        odds_check_calls = eligible
        scan_calls = 0
        match_packet_calls = eligible
        handicap_calls = eligible
    else:
        odds_check_calls = eligible
        scan_calls = 0
        match_packet_calls = eligible
        handicap_calls = eligible

    web_search_calls = odds_check_calls + scan_calls + match_packet_calls
    model_calls = odds_check_calls + scan_calls + match_packet_calls + handicap_calls
    estimated_api_calls = model_calls
    if estimated_api_calls <= 10:
        band = "low"
    elif estimated_api_calls <= 40:
        band = "medium"
    else:
        band = "high"

    return CostEstimate(
        matches=eligible,
        mode=mode,
        max_full_handicaps=max_full_handicaps,
        odds_check_calls=odds_check_calls,
        scan_calls=scan_calls,
        match_packet_calls=match_packet_calls,
        handicap_calls=handicap_calls,
        web_search_calls=web_search_calls,
        model_calls=model_calls,
        estimated_api_calls=estimated_api_calls,
        rough_cost_band=band,
        warning="Rough estimate only; exact cost depends on token usage, search context, retries, and model pricing.",
    )
