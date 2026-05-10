from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from app.config import get_settings
from app.dossier import slugify
from app.schemas import MatchPacketResearch, ResearchDossier, SourceSummary, WebMatchCandidate, WebOddsSnapshot
from app.source_logger import extract_source_summaries, merge_source_summaries


class MatchPacketResearchError(RuntimeError):
    pass


def _cache_path(match: WebMatchCandidate, slate_date: str) -> Path:
    return get_settings().data_dir / "cache" / f"match-packet-{slate_date}-{slugify(match.match_name)}.json"


def load_cached_match_packet(match: WebMatchCandidate, slate_date: str) -> MatchPacketResearch | None:
    path = _cache_path(match, slate_date)
    if not path.exists():
        return None
    return MatchPacketResearch.model_validate_json(path.read_text(encoding="utf-8"))


def cache_match_packet(packet: MatchPacketResearch, match: WebMatchCandidate, slate_date: str) -> Path:
    path = _cache_path(match, slate_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(packet.model_dump(mode="json"), indent=2), encoding="utf-8")
    return path


def _instructions(*, allow_non_upcoming: bool = False) -> str:
    fixture_rule = (
        "- Backtesting mode is enabled; do not skip solely because the fixture is finished/live.\n"
        if allow_non_upcoming
        else "- If fixture is not upcoming, set should_skip true.\n"
    )
    return """You build one combined betting match packet using hosted web_search.

Gather current 1X2 odds, team news, injuries, probable/confirmed lineups, motivation, and tactical matchup notes.

Rules:
- Use ONE structured MatchPacketResearch output.
- If all three 1X2 odds are not clearly found, set skip_recommendation.should_skip true.
- If odds_confidence < 0.65, set should_skip true.
- If research_confidence < 0.50, set should_skip true.
""" + fixture_rule + """\
- Do not guess odds.
- Do not infer odds from predictions.
- Prefer official club/league pages, reputable match previews, and clear odds pages.
- Ignore stale odds and stale articles.
- If odds conflict, use a conservative consensus or best clearly available price, but warn.
- Cap useful source summaries to 8-12."""


def research_match_packet(
    match: WebMatchCandidate,
    slate_date: str,
    *,
    skip_existing: bool = True,
    allow_non_upcoming: bool = False,
) -> tuple[MatchPacketResearch, bool]:
    if skip_existing:
        cached = load_cached_match_packet(match, slate_date)
        if cached is not None:
            return cached, True

    settings = get_settings()
    client = OpenAI(api_key=settings.require_openai_api_key())
    prompt = f"""Build a combined match packet.

Date: {slate_date}
Match: {match.match_name}
Home: {match.home_team}
Away: {match.away_team}
League: {match.league}
Kickoff UTC: {match.kickoff_time_utc or "unknown"}
Kickoff status: {match.kickoff_status}
Fixture confidence: {match.fixture_confidence:.2f}
Known fixture sources: {", ".join(match.source_urls) or "none"}
"""
    try:
        response = client.responses.parse(
            model=settings.openai_model_research,
            instructions=_instructions(allow_non_upcoming=allow_non_upcoming),
            input=prompt,
            tools=[{"type": "web_search", "search_context_size": "high"}],
            include=["web_search_call.action.sources"],
            text_format=MatchPacketResearch,
        )
    except Exception as exc:
        raise MatchPacketResearchError(f"Match-packet research failed for {match.match_name}.") from exc

    packet = response.output_parsed
    if packet is None:
        raise MatchPacketResearchError(f"OpenAI returned no MatchPacketResearch for {match.match_name}.")

    packet.research.source_summaries = merge_source_summaries(
        packet.research.source_summaries,
        extract_source_summaries(response),
    )
    if not packet.odds.has_complete_1x2():
        packet.skip_recommendation.should_skip = True
        packet.skip_recommendation.reason = packet.skip_recommendation.reason or "Missing complete 1X2 odds."
    elif packet.odds.odds_confidence < 0.65:
        packet.skip_recommendation.should_skip = True
        packet.skip_recommendation.reason = f"Odds confidence {packet.odds.odds_confidence:.2f} below 0.65."
    elif packet.research.research_confidence < 0.50:
        packet.skip_recommendation.should_skip = True
        packet.skip_recommendation.reason = f"Research confidence {packet.research.research_confidence:.2f} below 0.50."
    elif not allow_non_upcoming and match.kickoff_status != "upcoming":
        packet.skip_recommendation.should_skip = True
        packet.skip_recommendation.reason = f"Fixture is {match.kickoff_status}, not upcoming."

    cache_match_packet(packet, match, slate_date)
    return packet, False


def packet_to_odds_snapshot(packet: MatchPacketResearch) -> WebOddsSnapshot:
    urls = [source.url for source in packet.research.source_summaries if source.url]
    return WebOddsSnapshot(
        match_name=packet.match_name,
        home_team=packet.home_team,
        away_team=packet.away_team,
        league=packet.league,
        odds_timestamp_utc=datetime.now(timezone.utc).isoformat(),
        home_american=packet.odds.home_american,
        draw_american=packet.odds.draw_american,
        away_american=packet.odds.away_american,
        odds_format_original=packet.odds.odds_format_original,
        source_summaries=packet.research.source_summaries,
        source_urls=urls,
        bookmaker_or_site=packet.odds.bookmaker_or_site,
        odds_confidence=packet.odds.odds_confidence,
        odds_recency_score=packet.odds.odds_recency_score,
        warnings=packet.odds.warnings,
        all_found_prices_json=packet.odds.all_found_prices_json,
    )


def packet_to_research_dossier(packet: MatchPacketResearch, market_odds, market_no_vig, slate_date: str) -> ResearchDossier:
    return ResearchDossier(
        match_name=packet.match_name,
        home_team=packet.home_team,
        away_team=packet.away_team,
        competition=packet.league,
        match_date=slate_date,
        market_odds=market_odds,
        market_no_vig=market_no_vig,
        source_summaries=packet.research.source_summaries[:12],
        source_warnings=packet.research.source_warnings,
        lineup_confidence=packet.research.lineup_confidence,
        injury_confidence=packet.research.injury_confidence,
        research_confidence=packet.research.research_confidence,
        odds_confidence=packet.odds.odds_confidence,
        confirmed_or_probable_lineups=packet.research.confirmed_or_probable_lineups,
        injuries_suspensions=packet.research.injuries_suspensions,
        team_motivation=packet.research.team_motivation,
        recent_form=packet.research.recent_form,
        tactical_notes=packet.research.tactical_notes,
        set_piece_notes=packet.research.set_piece_notes,
        pressing_notes=packet.research.pressing_notes,
        transition_notes=packet.research.transition_notes,
        bench_notes=packet.research.bench_notes,
        manager_coaching_notes=packet.research.manager_coaching_notes,
        uncertainty_flags=packet.research.uncertainty_flags,
        raw_research_notes="Generated by combined match-packet researcher.",
    )
