# Data section: what exists now, and what the CRSP work changes

Written before any CRSP code (task 1 of the CRSP queue).

## What the data section does today

| File | What it does | Who uses it |
|---|---|---|
| `engine/data.py` | `PointInTimeView`, the look-ahead guard: a read-only window over a price frame that cannot return rows after the cursor. `load_panel()` reads a single-instrument CSV/frame and rejects duplicate timestamps. | `engine/backtest.py`, `engine/strategies.py`, `tests/test_leak_guard.py` |
| `engine/real_data.py` | Downloads real prices for 8 still-listed tickers from yfinance (adjusted close, scaled open), caches them to `data/prices.parquet`, and warns that the sample is survivorship-biased. Keyed by **ticker**. No delistings, no corporate-action events, no quality checks. | `run_real.py` |
| `engine/universe.py` | The **fake market**: random-walk names, some of which delist with a made-up terminal return. `Universe` / `Listing` give point-in-time membership. | `engine/portfolio.py`, `run_survivorship.py`, `run_real.py`, `tests/test_survivorship.py` |
| `.gitignore` | Already ignores `data/` and `*.parquet`. Its comment says everything there is reproducible from a seed, which stops being true once licensed CRSP data lands there. | n/a |

Files the existing data code reads or writes on disk: `data/prices.parquet` (yfinance cache). `engine/intraday.py` also caches to `data/`, but it belongs to the execution code, not the data section.

## What will be replaced

Nothing gets deleted or rewritten. The yfinance loader in `engine/real_data.py` is the part that the CRSP pipeline **supersedes** as the real-data source: it is ticker-keyed, survivor-only and has no delisting or event data. It stays as it is, because `run_real.py` (a runner, outside the data section) imports it. Pointing `run_real.py` at CRSP is your call and not part of this queue.

`engine/data.py` (the look-ahead guard) and `engine/universe.py` (the fake market) are **not changed**.

## Every file this queue will change or add

New (all inside the data section, under `engine/crsp/`):

- `engine/crsp/__init__.py`
- `engine/crsp/settings.py`: the one settings file. Holds every number you chose (`START_DATE`, `END_DATE`, `MAX_GAP_DAYS`, the jump thresholds, the two missing-delisting returns) and nothing else.
- `engine/crsp/codes.py`: the agreed CIZ code choices: no-trade and missing price flags, the delisting row, the five-field common-share rule, and the merged/dropped delisting mapping. Kept apart from `settings.py`, which holds numbers only.
- `engine/crsp/loader.py`: WRDS queries on the CIZ tables (`crsp.dsf_v2`, `stksecurityinfohist`, `stkdelists`, `stkdistributions`), yearly parquet chunks (task 2)
- `engine/crsp/checks.py`: the one-row-per-`permno`-and-`date` join check (task 3.4)
- `engine/crsp/duplicates.py`: task 3
- `engine/crsp/values.py`: negative and impossible values (task 4)
- `engine/crsp/missing.py`: gaps, forward fill, freezing (task 5)
- `engine/crsp/jumps.py`: jump flags and the `jump_review` table (task 6)
- `engine/crsp/events.py`: the splits/dividends `events` table and the return-rebuild check (task 7)
- `engine/crsp/delisting.py`: delisting returns (task 8)
- `engine/crsp/names.py`: date-correct names join (task 9)
- `engine/crsp/gatekeeper.py`: the one object that holds the clean data and hands out copies cut off at "today", with tomorrow's `openprc` hidden until the clock moves (task 10)
- `engine/crsp/universe_picker.py`: the monthly 500-company list, sized at the previous month end and grouped by `permco` (task 11)
- `engine/crsp/poison.py`: the poison test harness: garbage after a cutoff, outputs before it must not change. Written to take any function, so it can later wrap the whole engine (task 12)
- `engine/crsp/pipeline.py`: runs the steps in order (tasks 12 and 13)
- `engine/crsp/store.py`: runs the same cleaning on a batch of stocks at a time and keeps the cleaned data on disk, so 2000-2025 fits in memory (after task 13)
- `engine/crsp/quality.py`: counts what each step found and runs the pass/fail checks (task 13)
- `run_crsp_quality.py`: command-line entry point: pull, run, write the report (tasks 2, 12 and 13)
- `tests/test_crsp_*.py`: one test file per task, on small hand-made tables only, so CI never needs WRDS
- `requirements-crsp.txt`: `wrds`, kept out of `requirements.txt` so CI does not install it
- `docs/DATA_QUALITY.md`: the report from task 13. It holds counts only, no CRSP rows.
- `docs/DATA_QUALITY_ALL.md`: the same report for the full history, 2000 to 2025 (`python run_crsp_quality.py --all`).

The new gatekeeper is separate from `engine/data.py`'s `PointInTimeView`. That one guards the existing single-instrument backtest, and it stays as it is.

Changed:

- `.gitignore`: a separate "licensed data" block covering `data/`, `*.parquet` and `*.csv`
- `docs/DATA_SECTION.md`: this note
- `engine/portfolio.py` (task 8, agreed): a name delisting today is settled to cash and can no longer be bought at that day's rebalance. Before, it was still a member on its last day and could be bought back.

Not touched: `engine/backtest.py`, `engine/strategies.py`, `engine/execution.py`, `engine/intraday.py`, `engine/risk*.py`, `engine/multiple_testing.py`, `engine/reality_check.py`, `engine/tearsheet.py`, `engine/universe.py`, `engine/data.py`, `engine/real_data.py`, and every existing `run_*.py`.
