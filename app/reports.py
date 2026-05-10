from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.dossier import slugify


def _json_loads(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return fallback


def _float_value(row: dict[str, str | None], key: str, default: float = 0.0) -> float:
    value = row.get(key)
    if value in (None, ""):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _format_pct(value: float) -> str:
    return f"{value:.2%}"


def _format_signed_pct(value: float) -> str:
    return f"{value:+.2%}"


def _format_american(value: Any) -> str:
    if value in (None, ""):
        return "none"
    try:
        return f"{float(value):+.0f}"
    except (TypeError, ValueError):
        return str(value)


def predictions_csv_path() -> Path:
    return get_settings().data_dir / "predictions.csv"


def latest_prediction_row(path: Path | None = None) -> dict[str, str | None]:
    csv_path = path or predictions_csv_path()
    if not csv_path.exists():
        raise FileNotFoundError(f"No predictions file found at {csv_path}.")

    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise LookupError(f"No predictions have been logged in {csv_path}.")
    return rows[-1]


def _price_math(row: dict[str, str | None]) -> dict[str, Any]:
    parsed = _json_loads(row.get("price_math_json"), {})
    if isinstance(parsed, dict) and parsed:
        return parsed
    return {
        "listed_break_even_home": _float_value(row, "listed_break_even_home"),
        "listed_break_even_draw": _float_value(row, "listed_break_even_draw"),
        "listed_break_even_away": _float_value(row, "listed_break_even_away"),
        "fair_american_home": _float_value(row, "fair_american_home"),
        "fair_american_draw": _float_value(row, "fair_american_draw"),
        "fair_american_away": _float_value(row, "fair_american_away"),
        "ev_home_at_listed_odds": _float_value(row, "ev_home_at_listed_odds"),
        "ev_draw_at_listed_odds": _float_value(row, "ev_draw_at_listed_odds"),
        "ev_away_at_listed_odds": _float_value(row, "ev_away_at_listed_odds"),
        "minimum_acceptable_odds_for_recommended_side": row.get("minimum_acceptable_odds_for_recommended_side") or None,
    }


def _side_rows(row: dict[str, str | None], price_math: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "side": "home",
            "market": _float_value(row, "market_home"),
            "fair": _float_value(row, "fair_home"),
            "edge": _float_value(row, "edge_home"),
            "break_even": float(price_math.get("listed_break_even_home") or 0.0),
            "fair_american": price_math.get("fair_american_home"),
            "ev": float(price_math.get("ev_home_at_listed_odds") or 0.0),
        },
        {
            "side": "draw",
            "market": _float_value(row, "market_draw"),
            "fair": _float_value(row, "fair_draw"),
            "edge": _float_value(row, "edge_draw"),
            "break_even": float(price_math.get("listed_break_even_draw") or 0.0),
            "fair_american": price_math.get("fair_american_draw"),
            "ev": float(price_math.get("ev_draw_at_listed_odds") or 0.0),
        },
        {
            "side": "away",
            "market": _float_value(row, "market_away"),
            "fair": _float_value(row, "fair_away"),
            "edge": _float_value(row, "edge_away"),
            "break_even": float(price_math.get("listed_break_even_away") or 0.0),
            "fair_american": price_math.get("fair_american_away"),
            "ev": float(price_math.get("ev_away_at_listed_odds") or 0.0),
        },
    ]


def render_prediction_markdown(row: dict[str, str | None]) -> str:
    price_math = _price_math(row)
    sides = _side_rows(row, price_math)
    player_impacts = _json_loads(row.get("player_impacts_json"), [])
    feature_checklist = _json_loads(row.get("feature_checklist_json"), [])
    main_drivers = _json_loads(row.get("main_drivers_json"), [])
    anti_thesis = _json_loads(row.get("anti_thesis_json"), [])
    mind_changers = _json_loads(row.get("what_would_change_my_mind_json"), [])

    lines = [
        f"# Prediction Report: {row.get('match_name') or 'Unknown Match'}",
        "",
        f"- Timestamp UTC: {row.get('timestamp_utc') or 'unknown'}",
        f"- Home team: {row.get('home_team') or 'unknown'}",
        f"- Away team: {row.get('away_team') or 'unknown'}",
        f"- Dossier path: {row.get('dossier_path') or 'not logged'}",
        "",
        "## Market vs Fair vs Listed Break-even vs EV",
        "",
        "| Side | Market no-vig | Model fair | Listed break-even | Fair American | EV at listed |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in sides:
        lines.append(
            "| {side} | {market} | {fair} | {break_even} | {fair_american} | {ev} |".format(
                side=item["side"],
                market=_format_pct(item["market"]),
                fair=_format_pct(item["fair"]),
                break_even=_format_pct(item["break_even"]),
                fair_american=_format_american(item["fair_american"]),
                ev=_format_signed_pct(item["ev"]),
            )
        )

    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"- Recommended bet: {row.get('recommended_bet') or 'not logged'}",
            f"- Bet size: {row.get('bet_size') or 'not logged'}",
            f"- Minimum acceptable odds: {_format_american(price_math.get('minimum_acceptable_odds_for_recommended_side'))}",
            f"- Confidence: {_float_value(row, 'confidence'):.2f}",
            f"- Variance level: {row.get('variance_level') or 'not logged'}",
            "",
            "## Movement Summary",
            "",
            "| Side | Market no-vig | Model fair | Move |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for item in sides:
        lines.append(
            f"| {item['side']} | {_format_pct(item['market'])} | {_format_pct(item['fair'])} | {_format_signed_pct(item['edge'])} |"
        )

    lines.extend(["", "## Player Cards", ""])
    if player_impacts:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for impact in player_impacts:
            grouped.setdefault(str(impact.get("team") or "Unknown Team"), []).append(impact)
        for team, impacts in grouped.items():
            lines.extend([f"### {team}", ""])
            for impact in impacts:
                lines.append(
                    "- **{player}** ({status}, {role}; form {form}; risk {risk:.2f}, importance {importance:.2f}, matchup {matchup:.2f})".format(
                        player=impact.get("player") or "Unknown player",
                        status=impact.get("expected_status") or "unknown",
                        role=impact.get("role") or "role unknown",
                        form=impact.get("recent_form") or "unknown",
                        risk=float(impact.get("fitness_minutes_risk") or 0.0),
                        importance=float(impact.get("role_importance") or 0.0),
                        matchup=float(impact.get("matchup_relevance") or 0.0),
                    )
                )
                lines.append(f"  Positive: {impact.get('positive_impact') or 'not logged'}")
                lines.append(f"  Risk: {impact.get('risk_or_downgrade') or 'not logged'}")
            lines.append("")
    else:
        lines.append("No player impact cards logged.")

    lines.extend(["", "## Feature Checklist", ""])
    if feature_checklist:
        for assessment in feature_checklist:
            lines.extend(
                [
                    f"### {assessment.get('category') or 'unknown'}",
                    "",
                    f"- Edge side: {assessment.get('edge_side') or 'none'}",
                    f"- Probability impact: {_format_signed_pct(float(assessment.get('probability_impact') or 0.0))}",
                    f"- Confidence: {float(assessment.get('confidence') or 0.0):.2f}",
                    f"- Explanation: {assessment.get('explanation') or 'not logged'}",
                    "",
                ]
            )
    else:
        lines.append("No feature checklist logged.")

    lines.extend(["", "## Main Drivers", ""])
    if main_drivers:
        for driver in main_drivers:
            lines.append(
                "- **{feature}** ({side}, {impact}, confidence {confidence:.2f}): {explanation}".format(
                    feature=driver.get("feature") or "Unknown feature",
                    side=driver.get("side_helped") or "none",
                    impact=_format_signed_pct(float(driver.get("probability_impact") or 0.0)),
                    confidence=float(driver.get("confidence") or 0.0),
                    explanation=driver.get("explanation") or "not logged",
                )
            )
    else:
        lines.append("No main drivers logged.")

    lines.extend(["", "## Anti-Thesis", ""])
    lines.extend(f"- {item}" for item in anti_thesis) if anti_thesis else lines.append("No anti-thesis logged.")

    lines.extend(["", "## Double-Counting Warning", "", row.get("double_counting_warning") or "Not logged."])

    lines.extend(["", "## What Would Change My Mind", ""])
    lines.extend(f"- {item}" for item in mind_changers) if mind_changers else lines.append("No mind-changers logged.")

    lines.extend(["", "## Dossier Path", "", row.get("dossier_path") or "Not logged.", ""])
    return "\n".join(lines)


def export_latest_report(path: Path | None = None) -> Path:
    row = latest_prediction_row(path)
    settings = get_settings()
    reports_dir = settings.data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = reports_dir / f"{slugify(row.get('match_name') or 'latest-prediction')}-{timestamp}.md"
    report_path.write_text(render_prediction_markdown(row), encoding="utf-8")
    return report_path
