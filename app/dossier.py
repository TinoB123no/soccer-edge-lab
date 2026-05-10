from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.odds import break_even_probability_from_american
from app.schemas import MarketOdds, MarketProbabilities


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "match"


def save_dossier(match_slug: str, text: str) -> Path:
    settings = get_settings()
    dossier_dir = settings.data_dir / "dossiers"
    dossier_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = dossier_dir / f"{slugify(match_slug)}-{timestamp}.txt"
    path.write_text(text, encoding="utf-8")
    return path


def load_dossier(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def build_match_packet(
    match_name: str,
    home_team: str,
    away_team: str,
    market_odds: MarketOdds,
    market_no_vig: MarketProbabilities,
    dossier_text: str,
    tactical_notes: str | None = None,
) -> str:
    notes = tactical_notes.strip() if tactical_notes else "None provided."
    return f"""MATCH
Match name: {match_name}
Home team: {home_team}
Away team: {away_team}

MARKET ODDS - AMERICAN
Home: {market_odds.home_american}
Draw: {market_odds.draw_american}
Away: {market_odds.away_american}

MARKET NO-VIG PROBABILITIES
Home: {market_no_vig.home:.6f}
Draw: {market_no_vig.draw:.6f}
Away: {market_no_vig.away:.6f}

LISTED BREAK-EVEN PROBABILITIES
Home: {break_even_probability_from_american(market_odds.home_american):.6f}
Draw: {break_even_probability_from_american(market_odds.draw_american):.6f}
Away: {break_even_probability_from_american(market_odds.away_american):.6f}

USER TACTICAL NOTES
{notes}

PASTED MATCH DOSSIER
{dossier_text.strip()}
"""
