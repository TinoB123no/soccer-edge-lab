from __future__ import annotations

CORE_LEAGUES = [
    "England Premier League",
    "Spain La Liga",
    "Italy Serie A",
    "Germany Bundesliga",
    "France Ligue 1",
    "Netherlands Eredivisie",
    "Portugal Primeira Liga",
    "USA MLS",
    "UEFA Champions League",
    "UEFA Europa League",
    "UEFA Conference League",
]

EXPANDED_LEAGUES = [
    "Belgium Pro League",
    "Australia A-League",
    "Scotland Premiership",
    "Turkey Super Lig",
    "Greece Super League",
    "Mexico Liga MX",
    "Brazil Serie A",
    "Argentina Primera Division",
    "Japan J1 League",
    "South Korea K League",
    "Austria Bundesliga",
    "Denmark Superliga",
    "Switzerland Super League",
    "Copa Libertadores",
    "Copa Sudamericana",
]

PRESETS = {
    "core": CORE_LEAGUES,
    "expanded": EXPANDED_LEAGUES,
    "all": [*CORE_LEAGUES, *EXPANDED_LEAGUES],
}

ELITE_LIQUIDITY = {"England Premier League", "UEFA Champions League"}
HIGH_LIQUIDITY = {"Spain La Liga", "Germany Bundesliga", "Italy Serie A", "France Ligue 1", "UEFA Europa League"}
MEDIUM_LIQUIDITY = {
    "Netherlands Eredivisie",
    "Portugal Primeira Liga",
    "USA MLS",
    "Mexico Liga MX",
    "Brazil Serie A",
    "Argentina Primera Division",
    "Turkey Super Lig",
    "Scotland Premiership",
    "Belgium Pro League",
}


def resolve_leagues(value: str | None) -> list[str]:
    requested = (value or "core").strip()
    if requested in PRESETS:
        return PRESETS[requested]

    leagues: list[str] = []
    for part in requested.split(","):
        item = part.strip()
        if not item:
            continue
        if item in PRESETS:
            leagues.extend(PRESETS[item])
        else:
            leagues.append(item)

    seen: set[str] = set()
    deduped: list[str] = []
    for league in leagues:
        if league not in seen:
            seen.add(league)
            deduped.append(league)
    return deduped


def league_liquidity_level(league: str | None) -> str:
    if not league:
        return "unknown"
    if league in ELITE_LIQUIDITY:
        return "elite"
    if league in HIGH_LIQUIDITY:
        return "high"
    if league in MEDIUM_LIQUIDITY:
        return "medium"
    if league in PRESETS["all"]:
        return "low"
    return "unknown"
