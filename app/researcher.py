from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from app.config import get_settings
from app.dossier import slugify
from app.schemas import MarketOdds, MarketProbabilities, ResearchDossier
from app.source_logger import extract_source_summaries, merge_source_summaries


class ResearchError(RuntimeError):
    pass


def _research_instructions() -> str:
    return """You are a careful soccer match researcher building a betting dossier.

Use web_search to find current, relevant information about the match. Do not scrape sites manually.
Return a structured ResearchDossier only.

Research priorities:
- likely or confirmed lineups
- injuries and suspensions
- player availability, fitness, and minutes risk
- recent form and schedule congestion
- tactical matchup, pressing, transitions, set pieces
- bench strength by game state
- manager or coaching disruption
- motivation, competition context, and market liquidity

Rules:
- Do not invent facts. If a detail is unavailable or uncertain, say so in uncertainty_flags.
- Include only the top 8-12 relevant source summaries, not every raw search hit.
- Prioritize official club/team news, reputable sports outlets, and current predicted lineup pages.
- Score each useful source with source_quality_score and recency_score from 0 to 1.
- Warn in source_warnings if sources appear stale, fictional, contradictory, duplicate, or weak.
- Set lineup_confidence, injury_confidence, and research_confidence from 0 to 1.
- Keep raw_research_notes concise but useful for the handicapper.
- The market_no_vig field must exactly match the probabilities provided by the user."""


def _research_prompt(
    match_name: str,
    home_team: str,
    away_team: str,
    competition: str,
    match_date: str | None,
    market_odds: MarketOdds,
    market_no_vig: MarketProbabilities,
) -> str:
    return f"""Build a structured soccer betting research dossier.

Match name: {match_name}
Home team: {home_team}
Away team: {away_team}
Competition: {competition}
Match date: {match_date or "unknown"}

American odds:
Home: {market_odds.home_american}
Draw: {market_odds.draw_american}
Away: {market_odds.away_american}

Market no-vig probabilities:
Home: {market_no_vig.home:.6f}
Draw: {market_no_vig.draw:.6f}
Away: {market_no_vig.away:.6f}
"""


def research_match(
    match_name: str,
    home_team: str,
    away_team: str,
    competition: str,
    match_date: str | None,
    market_odds: MarketOdds,
    market_no_vig: MarketProbabilities,
    extra_instructions: str | None = None,
    odds_confidence: float | None = None,
) -> ResearchDossier:
    settings = get_settings()
    api_key = settings.require_openai_api_key()
    client = OpenAI(api_key=api_key)

    try:
        response = client.responses.parse(
            model=settings.openai_model_research,
            instructions=_research_instructions()
            + (f"\n\nAdditional instructions:\n{extra_instructions}" if extra_instructions else ""),
            input=_research_prompt(
                match_name=match_name,
                home_team=home_team,
                away_team=away_team,
                competition=competition,
                match_date=match_date,
                market_odds=market_odds,
                market_no_vig=market_no_vig,
            ),
            tools=[{"type": "web_search", "search_context_size": "high"}],
            include=["web_search_call.action.sources"],
            text_format=ResearchDossier,
        )
    except Exception as exc:
        raise ResearchError(
            "OpenAI web_search research failed or is unavailable. "
            "Use manual dossier mode with `python -m app.main handicap` for this match."
        ) from exc

    dossier = response.output_parsed
    if dossier is None:
        raise ResearchError(
            "OpenAI returned no structured ResearchDossier. "
            "Use manual dossier mode with `python -m app.main handicap` for this match."
        )

    response_sources = extract_source_summaries(response)
    dossier.source_summaries = merge_source_summaries(dossier.source_summaries, response_sources)
    if len(dossier.source_summaries) > 12:
        dossier.source_summaries = dossier.source_summaries[:12]
    if odds_confidence is not None:
        dossier.odds_confidence = odds_confidence
    return dossier


def dossier_to_markdown(dossier: ResearchDossier) -> str:
    source_lines = [
        f"- {source.title or 'Untitled'} ({source.date or 'date unknown'}): {source.url or 'URL unavailable'}\n"
        f"  Quality {source.source_quality_score:.2f}, recency {source.recency_score:.2f}. {source.summary}"
        for source in dossier.source_summaries
    ]
    uncertainty = "\n".join(f"- {flag}" for flag in dossier.uncertainty_flags) or "- None noted."
    source_warnings = "\n".join(f"- {warning}" for warning in dossier.source_warnings) or "- None noted."
    return f"""# {dossier.match_name}

Competition: {dossier.competition}
Match date: {dossier.match_date or "unknown"}
Home team: {dossier.home_team}
Away team: {dossier.away_team}

## Market

- Home odds: {dossier.market_odds.home_american}
- Draw odds: {dossier.market_odds.draw_american}
- Away odds: {dossier.market_odds.away_american}
- No-vig home: {dossier.market_no_vig.home:.6f}
- No-vig draw: {dossier.market_no_vig.draw:.6f}
- No-vig away: {dossier.market_no_vig.away:.6f}

## Sources

{chr(10).join(source_lines) if source_lines else "- No source metadata returned."}

## Research Confidence

- Lineup confidence: {dossier.lineup_confidence:.2f}
- Injury confidence: {dossier.injury_confidence:.2f}
- Research confidence: {dossier.research_confidence:.2f}

## Source Warnings

{source_warnings}

## Confirmed Or Probable Lineups

{dossier.confirmed_or_probable_lineups}

## Injuries And Suspensions

{dossier.injuries_suspensions}

## Team Motivation

{dossier.team_motivation}

## Recent Form

{dossier.recent_form}

## Tactical Notes

{dossier.tactical_notes}

## Set Pieces

{dossier.set_piece_notes}

## Pressing

{dossier.pressing_notes}

## Transition

{dossier.transition_notes}

## Bench

{dossier.bench_notes}

## Manager And Coaching

{dossier.manager_coaching_notes}

## Uncertainty Flags

{uncertainty}

## Raw Research Notes

{dossier.raw_research_notes}
"""


def save_research_dossier(dossier: ResearchDossier) -> tuple[Path, Path]:
    settings = get_settings()
    dossier_dir = settings.data_dir / "dossiers"
    dossier_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = dossier_dir / f"{slugify(dossier.match_name)}-research-{timestamp}"
    json_path = base.with_suffix(".json")
    markdown_path = base.with_suffix(".md")

    json_path.write_text(json.dumps(dossier.model_dump(mode="json"), indent=2), encoding="utf-8")
    markdown_path.write_text(dossier_to_markdown(dossier), encoding="utf-8")
    return markdown_path, json_path
