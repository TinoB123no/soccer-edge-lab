from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import get_settings


def latest_run_file() -> Path | None:
    slates_dir = get_settings().data_dir / "slates"
    if not slates_dir.exists():
        return None
    runs = sorted(slates_dir.glob("run-*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return runs[0] if runs else None


def render_slate_report(run: dict[str, Any]) -> str:
    lines = [
        f"# Daily Slate Report: {run.get('slate_date', 'unknown')}",
        "",
        "## Slate Summary",
        "",
        f"- Slate path: {run.get('slate_path') or 'not saved'}",
        f"- Mode: {run.get('mode') or 'unknown'}",
        f"- total_found: {run.get('total_found', run.get('matches_found', 0))}",
        f"- eligible_upcoming: {run.get('eligible_upcoming', run.get('upcoming_count', 0))}",
        f"- skipped_finished_live: {run.get('skipped_finished_live', 0)}",
        f"- skipped_unknown_kickoff: {run.get('skipped_unknown_kickoff', 0)}",
        f"- skipped_fixture_confidence: {run.get('skipped_fixture_confidence', 0)}",
        f"- odds_checked: {run.get('odds_checked', 0)}",
        f"- skipped_missing_or_low_confidence_odds: {run.get('skipped_missing_or_low_confidence_odds', 0)}",
        f"- scanned: {run.get('scanned', 0)}",
        f"- shortlisted: {run.get('shortlisted', 0)}",
        f"- full_match_packets_run: {run.get('full_match_packets_run', 0)}",
        f"- handicaps_run: {run.get('handicaps_run', run.get('matches_handicapped', 0))}",
        f"- no_bets: {run.get('no_bets', 0)}",
        f"- bets_logged: {run.get('bets_logged', run.get('recommended_bets', 0))}",
        f"- failures: {len(run.get('failures') or [])}",
        f"- Estimated API calls: {run.get('estimated_call_count', 0)}",
        f"- Estimated web-search calls: {run.get('estimated_web_search_calls', 0)}",
        f"- Estimated model calls: {run.get('estimated_model_calls', 0)}",
        f"- cached_calls_reused: {run.get('cached_calls_reused', run.get('cached_calls', 0))}",
        f"- new_calls_made: {run.get('new_calls_made', run.get('new_calls', 0))}",
        f"- Shortlist path: {run.get('shortlist_path') or 'none'}",
        f"- Errors path: {run.get('errors_path') or 'none'}",
        "",
        "## Final Processing Status",
        "",
    ]
    final_statuses = run.get("final_statuses") or []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in final_statuses:
        grouped.setdefault(item.get("final_processing_status", "unknown"), []).append(item)
    if grouped:
        for status, items in grouped.items():
            lines.extend(["", f"### {status}", ""])
            for item in items:
                suffix = f" [{item.get('stage_history')}]" if item.get("stage_history") else ""
                lines.append(f"- {item.get('match_name')}: {item.get('reason')}{suffix}")
    else:
        lines.append("No final processing statuses recorded.")

    lines.extend(["", "## Scan Shortlist", ""])
    shortlist = run.get("scan_shortlist") or []
    lines.extend(
        f"- {item.get('match_name')}: {item.get('possible_edge_side')} / {item.get('estimated_edge_band')} "
        f"(confidence {item.get('confidence')}) - {item.get('reason')}"
        for item in shortlist
    ) if shortlist else lines.append("No scan shortlist recorded.")

    skipped = run.get("skipped") or []
    lines.extend(["", "## Skipped Matches And Reasons", ""])
    lines.extend(f"- {item.get('match_name')}: {item.get('reason')}" for item in skipped) if skipped else lines.append(
        "No skipped matches recorded."
    )

    lines.extend(["", "## All No-Bet Predictions", ""])
    no_bets = run.get("no_bet_predictions") or []
    lines.extend(f"- {item.get('match_name')}: {item.get('reason')}" for item in no_bets) if no_bets else lines.append(
        "No no-bet predictions recorded."
    )

    lines.extend(["", "## Recommended Bets", ""])
    bets = run.get("recommended_bet_rows") or []
    lines.extend(f"- {item.get('match_name')}: {item.get('bet')}" for item in bets) if bets else lines.append(
        "No recommended bets recorded."
    )

    lines.extend(["", "## Top Model Edges", "", "See prediction reports for detailed edge ordering."])
    lines.extend(["", "## Low-Confidence List", ""])
    warnings = run.get("warnings") or []
    lines.extend(f"- {warning}" for warning in warnings) if warnings else lines.append("No warnings recorded.")

    lines.extend(["", "## Source/Odds Warnings", ""])
    lines.extend(f"- {warning}" for warning in warnings) if warnings else lines.append("No source or odds warnings recorded.")

    lines.extend(["", "## Errors", ""])
    failures = run.get("failures") or []
    lines.extend(f"- {item.get('match_name')}: {item.get('error')}" for item in failures) if failures else lines.append(
        "No errors recorded."
    )

    lines.extend(
        [
            "",
            "## Links And Paths",
            "",
            f"- Slate JSON: {run.get('slate_path') or 'not saved'}",
            f"- Errors JSON: {run.get('errors_path') or 'none'}",
            "",
        ]
    )
    return "\n".join(lines)


def export_slate_report(run_path: Path | None = None) -> Path:
    source = run_path or latest_run_file()
    if source is None:
        raise FileNotFoundError("No daily run JSON found in data/slates/. Run daily-run first.")
    run = json.loads(source.read_text(encoding="utf-8"))
    reports_dir = get_settings().data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = reports_dir / f"slate-report-{run.get('slate_date', 'unknown')}-{timestamp}.md"
    path.write_text(render_slate_report(run), encoding="utf-8")
    return path
