"""Every number chosen for the CRSP data section, and nothing else.

Code elsewhere in `engine/crsp/` imports these. No threshold, date or default
return is written inline anywhere else: change a value here and the whole data
section follows. The CIZ code choices (which flag means what) are not numbers
and live in `engine/crsp/codes.py`.
"""

# ---- sample window ----------------------------------------------------------
START_DATE = "2000-01-01"
# Latest date in this account's CIZ daily file (crsp.dsf_v2), checked on
# 2026-12-17. The legacy crsp.dsf stops at 2024-12-31 and is no longer updated.
END_DATE = "2025-12-31"

# ---- duplicates (task 3) ----------------------------------------------------
# Two rows for the same permno and date: keep the one whose price is within
# this fraction of previous price x (1 + DlyRetx), the previous price first
# adjusted for any split that day.
DUPLICATE_PRICE_TOLERANCE = 0.005

# ---- missing data (task 5) --------------------------------------------------
MAX_GAP_DAYS = 10            # trading days a gap may last before the stock is frozen
                             # (and a holding in it is closed, in the backtest)

# ---- extreme jumps (task 6) -------------------------------------------------
JUMP_MULTIPLE = 10           # flag if |ret| > JUMP_MULTIPLE x usual wobble ...
JUMP_WINDOW_DAYS = 60        # ... the wobble being the std of the past 60 returns
JUMP_MIN_MOVE = 0.20         # ... and |ret| is also above 20%
NEW_STOCK_JUMP = 0.50        # fewer than JUMP_WINDOW_DAYS of history: flag above 50%

# ---- splits and dividends (task 7) ------------------------------------------
# Returns rebuilt from prices, splits and cash must be within this many return
# units (0.001 = 0.1 percentage point) of CRSP's DlyRet to count as matching.
REBUILD_TOLERANCE = 0.001

# ---- monthly universe (task 11) ---------------------------------------------
UNIVERSE_SIZE = 500          # companies kept each month, largest first

# ---- poison test (task 12) --------------------------------------------------
# Prices and returns from this date on are replaced with garbage; every output
# known before it must come out identical.
POISON_CUTOFF = "2015-01-01"

# ---- delisting returns when CRSP has none (task 8) --------------------------
MISSING_DELIST_RETURN_DROPPED = -1.00   # also run at -0.30
MISSING_DELIST_RETURN_MERGED = 0.00

# ---- backtest (docs/CRSP_BACKTEST_PLAN.md) -----------------------------------
LAST_OPEN_YEAR = 2017                    # results after this year stay unopened until the end
ACCOUNT_USD = 10_000_000.0
HOLD_NAMES = 50                          # per side
MOMENTUM_MONTHS = (3, 6, 9, 12)          # versions; each skips the latest month
MOMENTUM_SKIP_MONTHS = 1
REVERSAL_DAYS = (5, 10, 21)              # versions
REVERSAL_SIDE_WEIGHT = 0.50              # $5m long and $5m short on a $10m account
WAIT_MONTHS = 3                          # momentum rule 2: wait this long off the list
BORROW_ANNUAL = 0.005                    # fee on the amount shorted
VOLUME_WINDOW_DAYS = 60
FIRST_TRADE_MONTH = "2001-02"            # 12-month momentum needs a year of prices first
TRAIN_MONTHS, VALIDATE_MONTHS, SKIP_MONTHS, TEST_MONTHS = 36, 12, 1, 2
FINALISTS = 2                            # versions that go from training to validation

# ---- risk report (docs/RISK_PLAN.md) -----------------------------------------
VAR_WINDOW_DAYS = 500                    # past days today's stocks are put through: 2 years
VAR_LEVELS = (0.95, 0.99)
VAR_RECENT_WEIGHT = 0.94                 # second version: a day's weight, against the day after it
VAR_RECENT_FIRST_DAY = "2026-01-01"      # second version: never run on an earlier day
VAR_TEST_LINE = 0.05                     # a test result under this means the estimate failed
REPLAYS = {"2008": ("2008-01-01", "2008-12-31"), "March 2020": ("2020-03-01", "2020-03-31")}

# ---- running on 2026 (docs/LIVE_2026_PLAN.md) --------------------------------
LIVE_OPEN_UNTIL = "2026-06-30"           # no later day is ever asked for
SOURCE_GAP = 0.01                        # Alpaca and Yahoo differ by more than this: check the day
MATCH_TOLERANCE = 0.001                  # a free price and CRSP's are the same if within this fraction ...
MATCH_SHARE = 0.90                       # ... and it is the same stock if that holds on this share of days
FIRST_TEMPORARY_NUMBER = 900001          # for a company CRSP has no number for yet
CANDIDATES = 800                         # share counts are looked up for this many, by last known size
                                         # and again by dollars traded in the month
REPORT_LOOKBACK_DAYS = 400               # first report read: this long before the first list
SHARE_TOLERANCE = 0.05                   # a class on a report is CRSP's stock if its count is this close
REPORT_MAX_AGE_DAYS = 135                # companies report every quarter: an older count means one is missing
SHARE_JUMP_LIMIT = 100                   # a count this many times the last one, or less than one part in it, is a typo
DEAL_WINDOW_DAYS = 30                    # a buyout or removal is looked for this long after the last price
