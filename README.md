# soccer-edge-lab

`soccer-edge-lab` is a local Python 3.11+ research app for logging LLM-assisted soccer betting handicaps.

The v2 workflow has three paths:

1. Manual dossier mode: paste your own match dossier and listed 1X2 odds.
2. Research mode: use OpenAI Responses API hosted `web_search` to build a structured dossier, then optionally handicap it immediately.
3. Daily slate mode: use hosted `web_search` to find fixtures and public-web odds, research team news, handicap matches, log predictions, and record recommended bets for later grading.

All paths convert listed odds to no-vig market probabilities, treat the market as the starting prior, send a structured packet to the OpenAI API, receive fair probabilities plus price-based EV math, and log every prediction to CSV.

This version does not scrape websites manually and does not train a betting model. Research mode uses OpenAI hosted `web_search`; if that tool is unavailable, use manual dossier mode.
Recommendations are based on expected value at the listed odds, not no-vig probability edge alone.
The app never places bets.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create your environment file:

```bash
cp .env.example .env
```

Then add your API key:

```bash
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4.1-mini
OPENAI_MODEL_SCAN=gpt-5.4-mini
OPENAI_MODEL_RESEARCH=gpt-5.4-mini
OPENAI_MODEL_HANDICAP=gpt-5.4-mini
OPENAI_MODEL_DEEP=gpt-5.5
USE_DEEP_MODEL_FOR_LARGE_EDGES=false
DAILY_MAX_MATCHES=20
DAILY_MIN_EDGE=0.025
DAILY_MIN_EV=0.01
DAILY_MIN_CONFIDENCE=0.50
DAILY_SKIP_EXISTING=true
DAILY_REQUIRE_CONFIRMED_ODDS=true
DAILY_DEFAULT_LEAGUES=core
```

No private API keys are hardcoded in this project.

## Initialize Files

```bash
python -m app.main init
```

This creates the data folders, prompt files, `.env.example`, `predictions.csv`, `results.csv`, and `data/reports/` if they are missing.

## Convert Odds

```bash
python -m app.main odds --home 150 --draw 285 --away 160
```

The command prints raw implied probabilities and normalized no-vig probabilities for the 1X2 market.

## Run A Handicap

```bash
python -m app.main handicap
```

The CLI asks for match metadata, American odds, pasted dossier text, and optional tactical notes. End each pasted text block with a line containing only:

```text
END
```

The prediction is printed with Rich and appended to `data/predictions.csv`.
The report compares market no-vig probability, model fair probability, listed break-even probability, fair American odds, and EV per unit stake at the listed price.

## Research A Match

```bash
python -m app.main research
```

The CLI asks for match name, teams, competition, match date if known, and American odds. It then calls the OpenAI Responses API with hosted `web_search`, saves a structured research dossier as Markdown and JSON in `data/dossiers/`, prints a summary, and asks whether to run the handicapper immediately.

The research dossier includes source summaries when available, likely lineups, injuries and suspensions, motivation, recent form, tactical notes, set pieces, pressing, transitions, bench notes, coaching notes, uncertainty flags, source warnings, source quality and recency scores, lineup confidence, injury confidence, research confidence, and raw research notes.

Research mode limits useful source summaries to the top relevant sources, prioritizes official club/team news, reputable sports outlets, and current predicted lineup pages, and flags stale, contradictory, duplicate, fictional, or weak source patterns.

If hosted `web_search` errors or is unavailable for your account/model, the command exits gracefully and tells you to use manual dossier mode.

## Build A Web Slate

Safe preview without OpenAI calls:

```bash
python -m app.main web-slate --dry-run --leagues core --max-matches 5
```

Live fixture discovery with hosted `web_search`:

```bash
python -m app.main web-slate --no-dry-run --leagues core --max-matches 5
```

Supported presets are `core`, `expanded`, and `all`. You can also pass comma-separated league names.
By default, `web-slate` uses `--future-only` and excludes live, finished, and unknown-kickoff matches. Use `--allow-unknown-kickoff` only when you intentionally want to override that safety check. Use `--include-finished` only when intentionally collecting completed fixtures for backtesting.

## Check Slate Odds

`odds-check-slate` is the cheap odds gate used before scan/full research:

```bash
python -m app.main odds-check-slate --dry-run --leagues core --max-matches 10
python -m app.main odds-check-slate --no-dry-run --leagues core --max-matches 10
```

It checks only eligible upcoming matches and prints whether complete home/draw/away 1X2 odds were found, the prices, odds confidence, source, and warnings. `daily-run --mode scan-first` will not scan a match unless complete 1X2 odds are found and `odds_confidence` clears the configured threshold.

## Scan A Slate

`scan-slate` is a cheap first pass. It uses cached slate data when available, checks odds first, only scans upcoming matches with reliable complete 1X2 odds, and saves a shortlist for full handicap work.

```bash
python -m app.main scan-slate --dry-run --leagues core --max-matches 10
python -m app.main scan-slate --no-dry-run --leagues core --max-matches 10
```

The scan does not create final bets. It returns a `ScanDecision` for each scanned match and only shortlists matches with usable data quality, a plausible edge side, and at least 0.50 confidence.

## Estimate Cost

Before running paid calls, estimate the call counts:

```bash
python -m app.main estimate-cost --matches 20 --mode scan-first --max-full-handicaps 5
```

This estimates scan calls, combined match-packet research calls, handicap calls, web-search calls, and total model calls. It is a rough estimate only; exact cost depends on token usage, search context, retries, and model pricing.

## Daily Run

Safe dry run:

```bash
python -m app.main daily-run --dry-run --leagues core --max-matches 5 --mode scan-first
```

Live run:

```bash
python -m app.main daily-run --no-dry-run --confirm-spend --leagues core --max-matches 20 --mode scan-first --max-full-handicaps 5
```

Live daily runs use paid OpenAI API calls for web slate discovery, cheap odds checks, cheap scanning, combined match-packet research, and handicapping. The match-packet researcher uses one hosted `web_search` call per shortlisted match to gather public 1X2 odds plus team news, instead of separate odds and team-news calls. Public-web odds can be stale, inconsistent, region-specific, or mislabeled, so the app records `odds_confidence` and skips before scanning/handicapping when required odds confidence is too low. Research dossiers also include `research_confidence`, `lineup_confidence`, and `injury_confidence`; low research confidence blocks bet logging.
Daily run also defaults to `--future-only` and will not odds-check, scan, research, or handicap live/finished fixtures. Unknown-kickoff matches are skipped by default; use `--allow-unknown-kickoff` only for intentional manual override, and `--include-finished` only for backtesting.

Modes:

- `scan-first` (default): find the slate, odds-check eligible upcoming matches, scan only odds-confirmed matches, then run combined match-packet research and handicapper only on shortlisted matches, capped by `--max-full-handicaps`.
- `direct`: odds-check first, then skip the scan and run combined match-packet research plus handicapper on odds-confirmed eligible upcoming matches.
- `full`: odds-check first, then run the full pipeline on every eligible upcoming match, still capped by `--max-matches`.

Daily run logs every prediction to `data/predictions.csv` and logs only threshold-passing recommended bets to `data/bets.csv`. It does not auto-place bets.

Useful controls:

```bash
python -m app.main daily-run --dry-run --leagues all --max-matches 20 --mode scan-first
python -m app.main daily-run --no-dry-run --confirm-spend --min-ev 0.02 --min-confidence 0.60
python -m app.main daily-run --no-dry-run --confirm-spend --no-skip-existing
python -m app.main daily-run --no-dry-run --confirm-spend --refresh-slate
python -m app.main daily-run --no-dry-run --confirm-spend --refresh-research --refresh-handicap
```

Caching is aggressive by default:

- web slate by date/leagues
- odds check by match/date
- scan decision by match/date
- combined match packet by match/date
- handicap prediction by match/date/odds snapshot

When cached data is reused, the CLI and slate report say so. Use `--no-skip-existing` or the refresh flags when you intentionally want to rerun work.

## Show And Grade Bets

```bash
python -m app.main show-bets
python -m app.main show-bets --all
python -m app.main show-bets --date 2026-05-09 --status pending
```

Manual grading uses a results CSV with `match_name`, `home_goals`, `away_goals`, and `result`:

```bash
python -m app.main grade-bets --results-file data/results.csv
```

## Export Slate Report

```bash
python -m app.main export-slate-report
```

The slate report is written to `data/reports/` and includes a clean summary with `total_found`, `eligible_upcoming`, skipped finished/live, skipped unknown kickoff, odds checks, scans, shortlist count, full match packets, handicaps, no-bets, bets logged, failures, estimated call counts, and cached-vs-new calls.
It groups matches by one final processing status so the same match does not appear in contradictory skipped/shortlisted sections.

## Grade A Prediction

```bash
python -m app.main grade "Arsenal vs Chelsea" home
```

This looks up the latest logged prediction for the match and computes a 3-way Brier score.

## Show Or Export The Latest Prediction

Display the latest logged prediction without calling the API:

```bash
python -m app.main show-latest
```

Export the latest logged prediction to Markdown:

```bash
python -m app.main export-latest-report
```

Reports are written to `data/reports/` and include market/fair/break-even/EV math, recommendation, probability movement, player cards, feature checklist, anti-thesis, double-counting warning, mind-changers, and dossier path.

## Tests

```bash
python -m pytest
```

## OpenAI Structured Outputs

`app/researcher.py` uses the Responses API with hosted `web_search` for dossier building.

`app/handicapper.py` prefers the Responses API with Pydantic parsing when the installed OpenAI SDK supports it. If that method is unavailable, it falls back to another structured-output path exposed by the SDK. The rest of the app receives a validated `HandicapOutput` object either way.

Every handicap must include:

- player-by-player impact cards
- the full football feature checklist
- main drivers and anti-thesis
- double-counting warning
- what would change the recommendation
- nested `price_math` based on actual listed odds

## Research Disclaimer

This is research and logging software, not financial advice and not a promise of profit. Track every bet and every no-bet. Do not trust the model until it demonstrates calibration and profitability over a large sample of logged predictions. Audit at least 50 logged predictions before trusting any edge estimates.
