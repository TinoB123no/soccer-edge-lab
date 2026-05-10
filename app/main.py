from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from app.config import get_settings
from app.bet_tracker import ensure_bets_csv, grade_bets_from_results, read_bets
from app.cost_estimator import CostEstimate, estimate_daily_cost
from app.daily_runner import DailyRunOptions, run_daily_slate
from app.dossier import build_match_packet, save_dossier, slugify
from app.grader import append_result_stub, brier_score_3way, latest_prediction_for_match
from app.handicapper import handicap_match
from app.league_config import resolve_leagues
from app.logger import ensure_predictions_csv, log_prediction
from app.odds_checker import odds_check_skip_reason, odds_check_slate
from app.odds import break_even_probability_from_american, normalize_no_vig
from app.reporting import export_slate_report
from app.researcher import ResearchError, dossier_to_markdown, research_match, save_research_dossier
from app.reports import export_latest_report, latest_prediction_row, render_prediction_markdown
from app.schemas import HandicapOutput, MarketOdds, MarketProbabilities, ResearchDossier
from app.slate_scanner import scan_slate
from app.web_slate_finder import WebSlateError, find_web_slate, save_web_slate

app = typer.Typer(help="LLM-powered soccer betting research and handicapper v2.")
console = Console()

PROMPT_FILES = {
    "tino_constitution.txt": """Tino Soccer Betting Constitution

1. Start from the market no-vig probability, not from team opinions.
2. Never confuse “better team” with “value bet.”
3. Separate attacking routes from actual win probability.
4. Separate mean edge from variance.
5. Press resistance matters most as an interaction against teams that press.
6. Defensive volatility affects tail risk, not just average goals.
7. Injury impact depends on body part, position, role, days missed, minutes since return, and replacement dropoff.
8. Bench strength must be evaluated by game state: leading, tied, chasing.
9. Do not double-count related features.
10. Major Champions League/Premier League markets are liquid; shrink aggressive edges.
11. Always include the anti-thesis before final betting recommendation.
12. Prefer fair probability ranges mentally, but output one usable probability set.
13. If the edge is small and confidence is not high, recommend no bet.
14. Do not invent facts not contained in the dossier.
15. If the dossier is weak, say so and lower confidence.
""",
    "handicapper_system.txt": """You are a disciplined soccer betting analyst. Your job is to evaluate a match dossier and produce structured fair probabilities for the 1X2 market.

Rules:
- Start from the provided no-vig market probabilities.
- Treat the market as a strong prior.
- Your job is to adjust the market only when the dossier gives clear reasons.
- Do not make massive adjustments in liquid markets unless evidence is exceptional.
- Separate “who is better” from “what price is value.”
- Separate mean edge from variance.
- Check for double-counting.
- Always include reasons the bet could be wrong.
- Do not hallucinate injuries, lineups, odds, or news.
- If the information is uncertain, lower confidence.
- Calculate price-based EV from the listed odds and your fair probabilities.
- Do not recommend a bet unless it has positive EV at the listed odds.
- No-vig market edge alone is not enough to recommend a bet.
- Always complete the full feature checklist.
- Do not ignore a category because the dossier is thin; use near-zero impact and low confidence when evidence is missing.
- Evaluate player-by-player impact for key likely starters and important bench players.
- Output must match the required schema exactly.
""",
}


def _read_until_end(label: str) -> str:
    console.print(f"[bold]{label}[/bold] Type END on its own line when finished.")
    lines: list[str] = []
    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _market_probabilities_from_odds(odds: MarketOdds) -> MarketProbabilities:
    raw = {
        "home": break_even_probability_from_american(odds.home_american),
        "draw": break_even_probability_from_american(odds.draw_american),
        "away": break_even_probability_from_american(odds.away_american),
    }
    return MarketProbabilities(**normalize_no_vig(raw))


def _prompt_market_odds() -> MarketOdds:
    return MarketOdds(
        home_american=float(typer.prompt("Home American odds")),
        draw_american=float(typer.prompt("Draw American odds")),
        away_american=float(typer.prompt("Away American odds")),
    )


def _print_probability_table(title: str, rows: dict[str, float]) -> None:
    table = Table(title=title)
    table.add_column("Side")
    table.add_column("Probability", justify="right")
    for side, value in rows.items():
        table.add_row(side, f"{value:.2%}")
    console.print(table)


def _today_local() -> str:
    return datetime.now().date().isoformat()


def _validate_run_mode(mode: str) -> str:
    if mode not in {"direct", "full", "scan-first"}:
        raise typer.BadParameter("mode must be one of: direct, full, scan-first.")
    return mode


def _cost_estimate_panel(estimate: CostEstimate, *, upcoming_label: str = "Upcoming matches") -> Panel:
    return Panel(
        f"{upcoming_label}: {estimate.matches}\n"
        f"Odds-check calls: {estimate.odds_check_calls}\n"
        f"Scan calls: {estimate.scan_calls}\n"
        f"Full match-packet calls: up to {estimate.match_packet_calls}\n"
        f"Handicap calls: up to {estimate.handicap_calls}\n"
        f"Web-search calls: up to {estimate.web_search_calls}\n"
        f"Model calls: up to {estimate.model_calls}\n"
        f"Estimated API calls: {estimate.estimated_api_calls}\n"
        f"Rough cost band: {estimate.rough_cost_band}\n"
        f"{estimate.warning}",
        title="Cost Estimate",
    )


def _print_slate_summary(matches) -> None:
    if not matches:
        console.print(Panel("No fixtures returned. In dry-run mode this is expected.", title="Slate Summary"))
        return
    for match in matches:
        body = (
            f"[bold]League:[/bold] {match.league}\n"
            f"[bold]Kickoff:[/bold] {match.kickoff_time_local or match.kickoff_time_utc or 'unknown'}\n"
            f"[bold]Match:[/bold] {match.home_team} vs {match.away_team}\n"
            f"[bold]Fixture confidence:[/bold] {match.fixture_confidence:.2f}\n"
            f"[bold]Fixture status:[/bold] {match.fixture_status}\n"
            f"[bold]Kickoff status:[/bold] {match.kickoff_status}\n"
            f"{match.notes}"
        )
        console.print(Panel(body, title=match.match_name))


def _print_excluded_summary(matches) -> None:
    if not matches:
        return
    for match in matches:
        body = (
            f"[bold]League:[/bold] {match.league}\n"
            f"[bold]Kickoff:[/bold] {match.kickoff_time_local or match.kickoff_time_utc or 'unknown'}\n"
            f"[bold]Match:[/bold] {match.home_team} vs {match.away_team}\n"
            f"[bold]Kickoff status:[/bold] {match.kickoff_status}\n"
            f"[bold]Reason:[/bold] {match.exclude_reason or 'Excluded by slate filter.'}"
        )
        console.print(Panel(body, title=f"Skipped - {match.match_name}"))


def _print_report(output: HandicapOutput, dossier_path: str | Path | None = None) -> None:
    price_math = output.price_math
    if price_math.minimum_acceptable_odds_for_recommended_side is None:
        minimum_acceptable = "none"
    else:
        minimum_acceptable = f"{price_math.minimum_acceptable_odds_for_recommended_side:+.0f}"

    price_table = Table(title="1. Market No-Vig vs Fair vs Listed Break-even vs EV", expand=False)
    price_table.add_column("Side")
    price_table.add_column("No-Vig", justify="right")
    price_table.add_column("Fair", justify="right")
    price_table.add_column("BE", justify="right")
    price_table.add_column("Fair $", justify="right")
    price_table.add_column("EV", justify="right")

    rows = [
        (
            "home",
            output.market_no_vig.home,
            output.fair_probabilities.home,
            price_math.listed_break_even_home,
            price_math.fair_american_home,
            price_math.ev_home_at_listed_odds,
        ),
        (
            "draw",
            output.market_no_vig.draw,
            output.fair_probabilities.draw,
            price_math.listed_break_even_draw,
            price_math.fair_american_draw,
            price_math.ev_draw_at_listed_odds,
        ),
        (
            "away",
            output.market_no_vig.away,
            output.fair_probabilities.away,
            price_math.listed_break_even_away,
            price_math.fair_american_away,
            price_math.ev_away_at_listed_odds,
        ),
    ]
    for side, market, fair, break_even, fair_american, ev in rows:
        price_table.add_row(
            side,
            f"{market:.2%}",
            f"{fair:.2%}",
            f"{break_even:.2%}",
            f"{fair_american:+.0f}",
            f"{ev:+.2%}",
        )
    console.print(price_table)

    console.print(
        Panel(
            f"[bold]Recommended bet:[/bold] {output.recommended_bet}\n"
            f"[bold]Bet size:[/bold] {output.bet_size}\n"
            f"[bold]Minimum acceptable odds:[/bold] {minimum_acceptable}\n"
            f"[bold]Confidence:[/bold] {output.confidence:.2f}\n"
            f"[bold]Variance:[/bold] {output.variance_level}",
            title="2. Recommendation",
        )
    )

    movement = Table(title="3. Probability Movement Summary")
    movement.add_column("Side")
    movement.add_column("Market No-Vig", justify="right")
    movement.add_column("Fair", justify="right")
    movement.add_column("Move", justify="right")
    for side, market, fair, edge in [
        ("home", output.market_no_vig.home, output.fair_probabilities.home, output.edge_home),
        ("draw", output.market_no_vig.draw, output.fair_probabilities.draw, output.edge_draw),
        ("away", output.market_no_vig.away, output.fair_probabilities.away, output.edge_away),
    ]:
        movement.add_row(side, f"{market:.2%}", f"{fair:.2%}", f"{edge:+.2%}")
    console.print(movement)

    grouped_players: dict[str, list[str]] = {}
    for impact in output.player_impacts:
        grouped_players.setdefault(impact.team, []).append(
            f"[bold]{impact.player}[/bold] ({impact.expected_status}; {impact.role}; form {impact.recent_form})\n"
            f"risk {impact.fitness_minutes_risk:.2f} | importance {impact.role_importance:.2f} | "
            f"matchup {impact.matchup_relevance:.2f}\n"
            f"+ {impact.positive_impact}\n"
            f"- {impact.risk_or_downgrade}"
        )
    if grouped_players:
        for team, cards in grouped_players.items():
            console.print(Panel("\n\n".join(f"- {card}" for card in cards), title=f"4. Player Impact Cards - {team}"))
    else:
        console.print(Panel("No player impact cards returned.", title="4. Player Impact Cards"))

    for assessment in output.feature_checklist:
        console.print(
            Panel(
                f"[bold]Edge:[/bold] {assessment.edge_side}\n"
                f"[bold]Impact:[/bold] {assessment.probability_impact:+.2%}\n"
                f"[bold]Confidence:[/bold] {assessment.confidence:.2f}\n\n"
                f"{assessment.explanation}",
                title=f"5. Feature Checklist - {assessment.category}",
            )
        )

    driver_lines = [
        f"- [bold]{driver.feature}[/bold] ({driver.side_helped}, {driver.probability_impact:+.2%}, "
        f"confidence {driver.confidence:.2f}): {driver.explanation}"
        for driver in output.main_drivers
    ]
    console.print(Panel("\n".join(driver_lines) if driver_lines else "No main drivers returned.", title="6. Main Drivers"))

    console.print(Panel("\n".join(output.anti_thesis), title="7. Anti-Thesis"))
    console.print(Panel(output.double_counting_warning, title="8. Double-Counting Warning"))
    console.print(Panel("\n".join(output.what_would_change_my_mind), title="9. What Would Change My Mind"))
    console.print(Panel(str(dossier_path or "manual dossier not saved"), title="10. Source/Dossier Path"))


def _print_research_summary(dossier: ResearchDossier, markdown_path: Path, json_path: Path) -> None:
    source_count = len(dossier.source_summaries)
    summary = (
        f"[bold]Match:[/bold] {dossier.match_name}\n"
        f"[bold]Competition:[/bold] {dossier.competition}\n"
        f"[bold]Date:[/bold] {dossier.match_date or 'unknown'}\n"
        f"[bold]Sources:[/bold] {source_count}\n"
        f"[bold]Lineup confidence:[/bold] {dossier.lineup_confidence:.2f}\n"
        f"[bold]Injury confidence:[/bold] {dossier.injury_confidence:.2f}\n"
        f"[bold]Research confidence:[/bold] {dossier.research_confidence:.2f}\n"
        f"[bold]Markdown:[/bold] {markdown_path}\n"
        f"[bold]JSON:[/bold] {json_path}"
    )
    console.print(Panel(summary, title="Research Dossier Saved"))
    if dossier.source_warnings:
        console.print(Panel("\n".join(dossier.source_warnings), title="Source Warnings"))
    if dossier.uncertainty_flags:
        console.print(Panel("\n".join(dossier.uncertainty_flags), title="Research Uncertainty Flags"))


@app.command("init")
def init_project() -> None:
    settings = get_settings()
    (settings.data_dir / "dossiers").mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "reports").mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "slates").mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "cache").mkdir(parents=True, exist_ok=True)
    settings.prompts_dir.mkdir(parents=True, exist_ok=True)
    ensure_predictions_csv()
    ensure_bets_csv()
    results = settings.data_dir / "results.csv"
    if not results.exists():
        results.write_text("timestamp_utc,match_name,actual_outcome,closing_odds\n", encoding="utf-8")
    env_example = Path(".env.example")
    if not env_example.exists():
        env_example.write_text(
            "OPENAI_API_KEY=\nOPENAI_MODEL=gpt-4.1-mini\nOPENAI_MODEL_SCAN=gpt-5.4-mini\n"
            "OPENAI_MODEL_RESEARCH=gpt-5.4-mini\nOPENAI_MODEL_HANDICAP=gpt-5.4-mini\n"
            "OPENAI_MODEL_DEEP=gpt-5.5\nUSE_DEEP_MODEL_FOR_LARGE_EDGES=false\n"
            "DATA_DIR=data\nPROMPTS_DIR=prompts\nDAILY_MAX_MATCHES=20\nDAILY_MIN_EDGE=0.025\n"
            "DAILY_MIN_EV=0.01\nDAILY_MIN_CONFIDENCE=0.50\nDAILY_SKIP_EXISTING=true\n"
            "DAILY_REQUIRE_CONFIRMED_ODDS=true\nDAILY_DEFAULT_LEAGUES=core\n",
            encoding="utf-8",
        )
    for name, content in PROMPT_FILES.items():
        path = settings.prompts_dir / name
        if not path.exists():
            path.write_text(content, encoding="utf-8")
    console.print("[green]Initialized soccer-edge-lab files.[/green]")


@app.command("odds")
def odds_command(
    home: float = typer.Option(..., help="Home American odds."),
    draw: float = typer.Option(..., help="Draw American odds."),
    away: float = typer.Option(..., help="Away American odds."),
) -> None:
    raw = {
        "home": break_even_probability_from_american(home),
        "draw": break_even_probability_from_american(draw),
        "away": break_even_probability_from_american(away),
    }
    no_vig = normalize_no_vig(raw)
    _print_probability_table("Raw Implied", raw)
    _print_probability_table("No-Vig", no_vig)


@app.command("handicap")
def handicap_command() -> None:
    match_name = typer.prompt("Match name")
    home_team = typer.prompt("Home team")
    away_team = typer.prompt("Away team")
    market_odds = _prompt_market_odds()
    dossier_text = _read_until_end("Paste dossier text.")
    tactical_notes = _read_until_end("Paste optional tactical notes.")
    market_no_vig = _market_probabilities_from_odds(market_odds)
    packet = build_match_packet(
        match_name=match_name,
        home_team=home_team,
        away_team=away_team,
        market_odds=market_odds,
        market_no_vig=market_no_vig,
        dossier_text=dossier_text,
        tactical_notes=tactical_notes,
    )
    dossier_path = save_dossier(slugify(match_name), packet)
    output = handicap_match(packet, market_no_vig, market_odds)
    _print_report(output, dossier_path)
    log_path = log_prediction(output, market_odds, dossier_path)
    console.print(f"[green]Logged prediction to {log_path}[/green]")


@app.command("show-latest")
def show_latest_command() -> None:
    try:
        row = latest_prediction_row()
    except (FileNotFoundError, LookupError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(Markdown(render_prediction_markdown(row)))


@app.command("export-latest-report")
def export_latest_report_command() -> None:
    try:
        report_path = export_latest_report()
    except (FileNotFoundError, LookupError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"[green]Exported latest report to {report_path}[/green]")


@app.command("web-slate")
def web_slate_command(
    slate_date: Optional[str] = typer.Option(None, "--date", help="Slate date in YYYY-MM-DD. Defaults to today."),
    leagues: Optional[str] = typer.Option(None, help="core, expanded, all, or comma-separated league names."),
    max_matches: Optional[int] = typer.Option(None, help="Maximum matches to return."),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run", help="Preview without OpenAI calls by default."),
    future_only: bool = typer.Option(True, "--future-only/--no-future-only", help="Only include not-yet-kicked matches."),
    include_finished: bool = typer.Option(False, "--include-finished", help="Include live/finished matches for backtesting."),
    allow_unknown_kickoff: bool = typer.Option(False, "--allow-unknown-kickoff", help="Allow unknown kickoff/status matches through the slate filter."),
    json_output: bool = typer.Option(False, "--json", help="Print structured JSON instead of Rich summary."),
) -> None:
    settings = get_settings()
    slate_date = slate_date or _today_local()
    leagues = leagues or settings.daily_default_leagues
    max_matches = max_matches or settings.daily_max_matches
    try:
        slate, cache_hit = find_web_slate(
            slate_date,
            leagues,
            max_matches,
            dry_run=dry_run,
            skip_existing=True,
            future_only=future_only,
            include_finished=include_finished,
            allow_unknown_kickoff=allow_unknown_kickoff,
        )
    except (RuntimeError, WebSlateError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    slate_path = save_web_slate(slate)
    if json_output:
        console.print(json.dumps(slate.model_dump(mode="json"), indent=2))
        return
    console.print(
        Panel(
            f"Date: {slate.slate_date}\n"
            f"Leagues: {', '.join(slate.leagues_requested)}\n"
            f"Matches: {len(slate.matches)}\n"
            f"Skipped by filter: {len(slate.excluded_matches)}\n"
            f"Slate confidence: {slate.slate_confidence:.2f}\n"
            f"Current UTC: {slate.current_time_utc}\n"
            f"Saved: {slate_path}\n"
            f"{'Reused cached slate.' if cache_hit else ''}",
            title="Web Slate",
        )
    )
    for warning in slate.warnings:
        console.print(Panel(warning, title="Warning"))
    console.print(Panel("Upcoming / eligible matches", title="Slate Filter"))
    _print_slate_summary(slate.matches)
    _print_excluded_summary(slate.excluded_matches)


@app.command("estimate-cost")
def estimate_cost_command(
    matches: int = typer.Option(..., "--matches", help="Number of eligible/upcoming matches to estimate."),
    mode: str = typer.Option("scan-first", "--mode", help="direct, full, or scan-first."),
    max_full_handicaps: int = typer.Option(5, "--max-full-handicaps", help="Full handicap cap for scan-first mode."),
    model_scan: Optional[str] = typer.Option(None, "--model-scan", help="Scan model name for display."),
    model_research: Optional[str] = typer.Option(None, "--model-research", help="Research model name for display."),
    model_handicap: Optional[str] = typer.Option(None, "--model-handicap", help="Handicap model name for display."),
) -> None:
    settings = get_settings()
    mode = _validate_run_mode(mode)
    estimate = estimate_daily_cost(matches, mode, max_full_handicaps)  # type: ignore[arg-type]
    console.print(_cost_estimate_panel(estimate))
    console.print(
        Panel(
            f"Scan model: {model_scan or settings.openai_model_scan}\n"
            f"Research model: {model_research or settings.openai_model_research}\n"
            f"Handicap model: {model_handicap or settings.openai_model_handicap}",
            title="Configured Models",
        )
    )


@app.command("odds-check-slate")
def odds_check_slate_command(
    slate_date: Optional[str] = typer.Option(None, "--date", help="Slate date in YYYY-MM-DD. Defaults to today."),
    leagues: Optional[str] = typer.Option(None, help="core, expanded, all, or comma-separated league names."),
    max_matches: Optional[int] = typer.Option(None, help="Maximum matches to check."),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run", help="Avoid OpenAI calls by default."),
    future_only: bool = typer.Option(True, "--future-only/--no-future-only", help="Only check not-yet-kicked matches."),
    include_finished: bool = typer.Option(False, "--include-finished", help="Include live/finished matches for backtesting."),
    allow_unknown_kickoff: bool = typer.Option(False, "--allow-unknown-kickoff", help="Allow unknown kickoff/status matches through the slate filter."),
    skip_existing: Optional[bool] = typer.Option(None, "--skip-existing/--no-skip-existing"),
    refresh_slate: bool = typer.Option(False, "--refresh-slate", help="Ignore cached slate."),
    refresh_odds: bool = typer.Option(False, "--refresh-odds", help="Ignore cached odds checks."),
) -> None:
    settings = get_settings()
    slate_date = slate_date or _today_local()
    leagues = leagues or settings.daily_default_leagues
    max_matches = max_matches or settings.daily_max_matches
    skip_existing_value = settings.daily_skip_existing if skip_existing is None else skip_existing
    try:
        slate, snapshots = odds_check_slate(
            slate_date,
            leagues,
            max_matches,
            dry_run=dry_run,
            skip_existing=skip_existing_value,
            future_only=future_only,
            include_finished=include_finished,
            allow_unknown_kickoff=allow_unknown_kickoff,
            refresh_slate=refresh_slate,
            refresh_odds=refresh_odds,
        )
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    complete = sum(1 for _, snapshot, _ in snapshots if odds_check_skip_reason(snapshot) is None)
    console.print(
        Panel(
            f"Date: {slate.slate_date}\n"
            f"Eligible slate matches: {len(slate.matches)}\n"
            f"Odds checks: {len(snapshots)}\n"
            f"Reliable complete 1X2: {complete}",
            title="Odds Check Slate",
        )
    )
    for match, snapshot, cache_hit in snapshots:
        skip = odds_check_skip_reason(snapshot)
        body = (
            f"Complete 1X2: {snapshot.has_complete_1x2()}\n"
            f"Home/draw/away: {snapshot.home_american} / {snapshot.draw_american} / {snapshot.away_american}\n"
            f"Odds confidence: {snapshot.odds_confidence:.2f}\n"
            f"Source: {snapshot.bookmaker_or_site or (snapshot.source_urls[0] if snapshot.source_urls else 'unknown')}\n"
            f"Cache: {'reused' if cache_hit else 'new/dry'}\n"
            f"Status: {skip or 'odds reliable enough for scan'}\n"
            f"Warnings: {'; '.join(snapshot.warnings) or 'none'}"
        )
        console.print(Panel(body, title=match.match_name))


@app.command("scan-slate")
def scan_slate_command(
    slate_date: Optional[str] = typer.Option(None, "--date", help="Slate date in YYYY-MM-DD. Defaults to today."),
    leagues: Optional[str] = typer.Option(None, help="core, expanded, all, or comma-separated league names."),
    max_matches: Optional[int] = typer.Option(None, help="Maximum matches to scan."),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run", help="Avoid OpenAI calls by default."),
    future_only: bool = typer.Option(True, "--future-only/--no-future-only", help="Only scan not-yet-kicked matches."),
    include_finished: bool = typer.Option(False, "--include-finished", help="Include live/finished matches for backtesting."),
    allow_unknown_kickoff: bool = typer.Option(False, "--allow-unknown-kickoff", help="Allow unknown kickoff/status matches through the slate filter."),
    skip_existing: Optional[bool] = typer.Option(None, "--skip-existing/--no-skip-existing"),
    refresh_slate: bool = typer.Option(False, "--refresh-slate", help="Ignore cached slate."),
    refresh_scan: bool = typer.Option(False, "--refresh-scan", help="Ignore cached scan decisions."),
    refresh_odds: bool = typer.Option(False, "--refresh-odds", help="Ignore cached odds checks."),
) -> None:
    settings = get_settings()
    slate_date = slate_date or _today_local()
    leagues = leagues or settings.daily_default_leagues
    max_matches = max_matches or settings.daily_max_matches
    skip_existing_value = settings.daily_skip_existing if skip_existing is None else skip_existing
    try:
        slate, decisions, shortlist_path = scan_slate(
            slate_date,
            leagues,
            max_matches,
            dry_run=dry_run,
            skip_existing=skip_existing_value,
            future_only=future_only,
            include_finished=include_finished,
            allow_unknown_kickoff=allow_unknown_kickoff,
            refresh_slate=refresh_slate,
            refresh_scan=refresh_scan,
            refresh_odds=refresh_odds,
        )
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    shortlisted = [decision for decision in decisions if decision.is_shortlisted()]
    console.print(
        Panel(
            f"Date: {slate.slate_date}\n"
            f"Eligible slate matches: {len(slate.matches)}\n"
            f"Scan decisions: {len(decisions)}\n"
            f"Shortlisted: {len(shortlisted)}\n"
            f"Shortlist path: {shortlist_path}",
            title="Scan Slate",
        )
    )
    for decision in decisions:
        console.print(
            Panel(
                f"Full handicap: {decision.should_full_handicap}\n"
                f"Possible edge: {decision.possible_edge_side} ({decision.estimated_edge_band})\n"
                f"Data quality: {decision.data_quality}\n"
                f"Confidence: {decision.confidence:.2f}\n"
                f"Reason: {decision.reason}",
                title=decision.match_name,
            )
        )


@app.command("daily-run")
def daily_run_command(
    slate_date: Optional[str] = typer.Option(None, "--date", help="Slate date in YYYY-MM-DD. Defaults to today."),
    leagues: Optional[str] = typer.Option(None, help="core, expanded, all, or comma-separated league names."),
    max_matches: Optional[int] = typer.Option(None, help="Maximum matches to process."),
    mode: str = typer.Option("scan-first", "--mode", help="direct, full, or scan-first."),
    max_full_handicaps: int = typer.Option(5, "--max-full-handicaps", help="Cap full handicaps in scan-first mode."),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run", help="Stop before paid research/handicap calls."),
    future_only: bool = typer.Option(True, "--future-only/--no-future-only", help="Only run not-yet-kicked matches."),
    include_finished: bool = typer.Option(False, "--include-finished", help="Allow live/finished matches for backtesting."),
    allow_unknown_kickoff: bool = typer.Option(False, "--allow-unknown-kickoff", help="Allow unknown kickoff/status matches through the daily filter."),
    confirm_spend: bool = typer.Option(False, "--confirm-spend", help="Required to run paid OpenAI calls."),
    research_only: bool = typer.Option(False, "--research-only", help="Research dossiers but skip handicapping."),
    handicap_only: bool = typer.Option(False, "--handicap-only", help="Reserved for cached handicap workflows."),
    skip_existing: Optional[bool] = typer.Option(None, "--skip-existing/--no-skip-existing"),
    min_edge: Optional[float] = typer.Option(None, help="Minimum model edge for bet logging."),
    min_ev: Optional[float] = typer.Option(None, help="Minimum EV for bet logging."),
    min_confidence: Optional[float] = typer.Option(None, help="Minimum handicap confidence for bet logging."),
    refresh_slate: bool = typer.Option(False, "--refresh-slate", help="Ignore cached slate."),
    refresh_research: bool = typer.Option(False, "--refresh-research", help="Ignore cached scan and match-packet research."),
    refresh_handicap: bool = typer.Option(False, "--refresh-handicap", help="Ignore cached handicap predictions."),
) -> None:
    settings = get_settings()
    slate_date = slate_date or _today_local()
    leagues = leagues or settings.daily_default_leagues
    max_matches = max_matches or settings.daily_max_matches
    mode = _validate_run_mode(mode)
    skip_existing_value = settings.daily_skip_existing if skip_existing is None else skip_existing
    estimate = estimate_daily_cost(max_matches, mode, max_full_handicaps)  # type: ignore[arg-type]
    console.print(_cost_estimate_panel(estimate))

    if not dry_run and not confirm_spend:
        league_count = len(resolve_leagues(leagues))
        if not typer.confirm(
            f"This can run paid OpenAI calls across {league_count} leagues. "
            f"Estimated API calls: {estimate.estimated_api_calls}. Continue?"
        ):
            raise typer.Exit(0)

    result = run_daily_slate(
        DailyRunOptions(
            slate_date=slate_date,
            leagues=leagues,
            max_matches=max_matches,
            mode=mode,  # type: ignore[arg-type]
            max_full_handicaps=max_full_handicaps,
            dry_run=dry_run,
            research_only=research_only,
            handicap_only=handicap_only,
            skip_existing=skip_existing_value,
            min_edge=settings.daily_min_edge if min_edge is None else min_edge,
            min_ev=settings.daily_min_ev if min_ev is None else min_ev,
            min_confidence=settings.daily_min_confidence if min_confidence is None else min_confidence,
            require_confirmed_odds=settings.daily_require_confirmed_odds,
            future_only=future_only,
            include_finished=include_finished,
            allow_unknown_kickoff=allow_unknown_kickoff,
            refresh_slate=refresh_slate,
            refresh_research=refresh_research,
            refresh_handicap=refresh_handicap,
        )
    )
    console.print(
        Panel(
            f"mode: {result.mode}\n"
            f"total_found: {result.total_found}\n"
            f"eligible_upcoming: {result.eligible_upcoming}\n"
            f"skipped_finished_live: {result.skipped_finished_live}\n"
            f"skipped_unknown_kickoff: {result.skipped_unknown_kickoff}\n"
            f"skipped_fixture_confidence: {result.skipped_fixture_confidence}\n"
            f"odds_checked: {result.odds_checked}\n"
            f"skipped_missing_or_low_confidence_odds: {result.skipped_missing_or_low_confidence_odds}\n"
            f"scanned: {result.scanned}\n"
            f"shortlisted: {result.shortlisted}\n"
            f"full_match_packets_run: {result.full_match_packets_run}\n"
            f"handicaps_run: {result.handicaps_run}\n"
            f"no-bets: {result.no_bets}\n"
            f"bets_logged: {result.bets_logged}\n"
            f"failures: {len(result.failures)}\n"
            f"cached_calls_reused: {result.cached_calls_reused}\n"
            f"new_calls_made: {result.new_calls_made}\n"
            f"estimated calls: {result.estimated_call_count}\n"
            f"shortlist path: {result.shortlist_path or 'none'}\n"
            f"slate path: {result.slate_path}\n"
            f"errors path: {result.errors_path or 'none'}",
            title="Daily Run Summary",
        )
    )
    for warning in result.warnings:
        console.print(Panel(warning, title="Warning"))
    grouped: dict[str, list[dict[str, str]]] = {}
    for item in result.final_statuses:
        grouped.setdefault(item.get("final_processing_status", "unknown"), []).append(item)
    for status, items in grouped.items():
        body = "\n".join(
            f"- {item.get('match_name')}: {item.get('reason')}"
            + (f" [{item.get('stage_history')}]" if item.get("stage_history") else "")
            for item in items
        )
        console.print(Panel(body, title=status))


@app.command("show-bets")
def show_bets_command(
    show_all: bool = typer.Option(False, "--all", help="Show all bets instead of pending only."),
    date: str | None = typer.Option(None, "--date", help="Filter by YYYY-MM-DD."),
    status: str | None = typer.Option(None, "--status", help="pending/won/lost/push/void."),
) -> None:
    rows = read_bets(include_all=show_all, date=date, status=status)
    if not rows:
        console.print(Panel("No matching bets found.", title="Bets"))
        return
    for row in rows:
        body = (
            f"[bold]Date:[/bold] {row.get('date')}\n"
            f"[bold]League:[/bold] {row.get('league')}\n"
            f"[bold]Bet:[/bold] {row.get('bet_side')} at {row.get('listed_odds')}\n"
            f"[bold]EV/confidence:[/bold] {row.get('ev')} / {row.get('confidence')}\n"
            f"[bold]Status:[/bold] {row.get('status')}\n"
            f"[bold]Dossier:[/bold] {row.get('dossier_path')}"
        )
        console.print(Panel(body, title=row.get("match_name") or "Bet"))


@app.command("grade-bets")
def grade_bets_command(
    results_file: Path = typer.Option(..., "--results-file", help="CSV with match_name,home_goals,away_goals,result."),
    date: str | None = typer.Option(None, "--date", help="Only grade bets from this date."),
) -> None:
    summary = grade_bets_from_results(results_file, date=date)
    console.print(
        Panel(
            f"graded: {summary['graded']:.0f}\n"
            f"profit/loss: {summary['profit_loss']:.2f}\n"
            f"hit rate: {summary['hit_rate']:.2%}\n"
            f"average EV: {summary['average_ev']:.3f}\n"
            f"average Brier: {summary['average_brier']:.3f}",
            title="Bet Grading",
        )
    )


@app.command("export-slate-report")
def export_slate_report_command() -> None:
    try:
        path = export_slate_report()
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    console.print(f"[green]Exported slate report to {path}[/green]")


@app.command("research")
def research_command() -> None:
    match_name = typer.prompt("Match name")
    home_team = typer.prompt("Home team")
    away_team = typer.prompt("Away team")
    competition = typer.prompt("Competition")
    match_date = typer.prompt("Match date if known", default="", show_default=False).strip() or None
    market_odds = _prompt_market_odds()
    market_no_vig = _market_probabilities_from_odds(market_odds)

    try:
        dossier = research_match(
            match_name=match_name,
            home_team=home_team,
            away_team=away_team,
            competition=competition,
            match_date=match_date,
            market_odds=market_odds,
            market_no_vig=market_no_vig,
        )
    except (ResearchError, RuntimeError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    markdown_path, json_path = save_research_dossier(dossier)
    _print_research_summary(dossier, markdown_path, json_path)

    if not typer.confirm("Run handicapper on this research dossier now?", default=True):
        return

    packet = build_match_packet(
        match_name=dossier.match_name,
        home_team=dossier.home_team,
        away_team=dossier.away_team,
        market_odds=dossier.market_odds,
        market_no_vig=dossier.market_no_vig,
        dossier_text=dossier_to_markdown(dossier),
        tactical_notes="Generated by the research command using OpenAI hosted web_search.",
    )
    output = handicap_match(packet, dossier.market_no_vig, dossier.market_odds)
    _print_report(output, markdown_path)
    log_path = log_prediction(output, dossier.market_odds, markdown_path)
    console.print(f"[green]Logged prediction to {log_path}[/green]")


@app.command("grade")
def grade_command(match_name: str, actual_outcome: str) -> None:
    if actual_outcome not in {"home", "draw", "away"}:
        raise typer.BadParameter("actual_outcome must be one of: home, draw, away.")
    prediction = latest_prediction_for_match(match_name)
    probs = {
        "home": float(prediction["fair_home"]),
        "draw": float(prediction["fair_draw"]),
        "away": float(prediction["fair_away"]),
    }
    score = brier_score_3way(probs, actual_outcome)  # type: ignore[arg-type]
    append_result_stub(match_name, actual_outcome)  # type: ignore[arg-type]
    console.print(f"Brier score for [bold]{match_name}[/bold]: [bold]{score:.4f}[/bold]")


if __name__ == "__main__":
    app()
