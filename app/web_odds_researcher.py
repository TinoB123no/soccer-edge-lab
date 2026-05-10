from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from app.config import get_settings
from app.dossier import slugify
from app.odds import odds_to_american
from app.schemas import WebMatchCandidate, WebOddsSnapshot
from app.source_logger import extract_source_summaries, merge_source_summaries


class WebOddsError(RuntimeError):
    pass


def convert_price_to_american(value: int | float | str, fmt: str) -> float:
    return odds_to_american(value, fmt)


def odds_are_complete(snapshot: WebOddsSnapshot) -> bool:
    return snapshot.has_complete_1x2()


def should_skip_for_odds(
    snapshot: WebOddsSnapshot,
    *,
    require_confirmed_odds: bool = True,
    min_confidence: float = 0.65,
) -> str | None:
    if not snapshot.has_complete_1x2():
        return "Incomplete 1X2 odds: home, draw, and away prices are required."
    if require_confirmed_odds and snapshot.odds_confidence < min_confidence:
        return f"Odds confidence {snapshot.odds_confidence:.2f} below required {min_confidence:.2f}."
    return None


def _cache_path(match: WebMatchCandidate, slate_date: str) -> Path:
    return get_settings().data_dir / "cache" / f"odds-{slate_date}-{slugify(match.match_name)}.json"


def load_cached_odds(match: WebMatchCandidate, slate_date: str) -> WebOddsSnapshot | None:
    path = _cache_path(match, slate_date)
    if not path.exists():
        return None
    return WebOddsSnapshot.model_validate_json(path.read_text(encoding="utf-8"))


def cache_odds(snapshot: WebOddsSnapshot, match: WebMatchCandidate, slate_date: str) -> Path:
    path = _cache_path(match, slate_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot.model_dump(mode="json"), indent=2), encoding="utf-8")
    return path


def _instructions() -> str:
    return """You research public-web soccer 1X2 odds using hosted web_search.

Instructions:
- Search for current match odds, moneyline, 1X2, betting odds.
- Prefer pages that clearly show home/draw/away prices for this specific fixture.
- If multiple sources agree, increase confidence.
- If sources conflict materially, choose a consensus or best clearly available price, but add warnings.
- If the page does not clearly identify home/draw/away, do not guess.
- If odds are stale, missing draw, or from a different match, mark odds_confidence low.
- Convert decimal/fractional odds to American if needed and record original format and conversion.
- Return only the structured WebOddsSnapshot."""


def research_web_odds(
    match: WebMatchCandidate,
    slate_date: str,
    *,
    skip_existing: bool = True,
) -> tuple[WebOddsSnapshot, bool]:
    if skip_existing:
        cached = load_cached_odds(match, slate_date)
        if cached is not None:
            return cached, True

    settings = get_settings()
    api_key = settings.require_openai_api_key()
    client = OpenAI(api_key=api_key)
    prompt = f"""Find current public 1X2 odds for this fixture.

Match: {match.match_name}
Home: {match.home_team}
Away: {match.away_team}
League: {match.league}
Date: {slate_date}
Kickoff local: {match.kickoff_time_local or "unknown"}
Kickoff UTC: {match.kickoff_time_utc or "unknown"}
"""
    try:
        response = client.responses.parse(
            model=settings.openai_model_research,
            instructions=_instructions(),
            input=prompt,
            tools=[{"type": "web_search", "search_context_size": "medium"}],
            include=["web_search_call.action.sources"],
            text_format=WebOddsSnapshot,
        )
    except Exception as exc:
        raise WebOddsError(f"OpenAI web_search odds research failed for {match.match_name}.") from exc

    snapshot = response.output_parsed
    if snapshot is None:
        raise WebOddsError(f"OpenAI returned no structured odds snapshot for {match.match_name}.")

    snapshot.source_summaries = merge_source_summaries(snapshot.source_summaries, extract_source_summaries(response))
    snapshot.source_urls = list(dict.fromkeys([*snapshot.source_urls, *[s.url for s in snapshot.source_summaries if s.url]]))
    if not snapshot.odds_timestamp_utc:
        snapshot.odds_timestamp_utc = datetime.now(timezone.utc).isoformat()
    cache_odds(snapshot, match, slate_date)
    return snapshot, False
