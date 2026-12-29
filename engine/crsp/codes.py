"""CIZ code choices: which CRSP flag values mean what, for this data section.

Every value here was agreed explicitly; none is a default picked by the code.
Code meanings come from CRSP's own flag table on WRDS (`crsp.metaflaginfo`),
and the old-to-new field split from CRSP's SIZ-to-CIZ cross reference
(`crsp.metasiztociz`), both read on 2026-12-17.
"""

# ---- daily price flag (DlyPrcFlg) --------------------------------------------
# The legacy file marked a no-trade day with a NEGATIVE price (the bid/ask
# average). CIZ keeps the price positive and says so in DlyPrcFlg instead.
NO_TRADE_PRICE_FLAGS = frozenset({"BA"})        # BA = Bid Ask Average

# Treated as missing: no trading, and the day counts toward the missing-data gap.
# NT = Not Tracked. SU is not listed in CRSP's flag table at all.
MISSING_PRICE_FLAGS = frozenset({"NT", "SU"})

# ---- delisting row in the daily file (DlyDelFlg) ------------------------------
# CIZ adds one extra daily row per delisting, dated the trading day after
# DelistingDt, with DlyDelFlg = 'Y'. Its DlyRet IS the delisting return
# (it equals StkDelists.DelRet in every case checked, 6,068 of 6,068 since
# 2015). It is a delisting event, not a trading day: tasks 4 and 5 skip it,
# even when its DlyPrc is 0 (flag DA, "Delisting Amount, no Delisting Price").
DELISTING_ROW_FLAG = "Y"

# ---- split days (distributions, DisType) --------------------------------------
# FRS = "Forward or Reverse Split". Its detail types are STKSPL (stock split)
# and STKDIV (stock dividend); both change the share count by DisFacPr, so both
# are split days for the price arithmetic.
SPLIT_DISTYPES = frozenset({"FRS"})

# Paid in cash: summed into the events table's cash_dividend_per_share (task 7).
#   CD  Cash Dividend          SD  Special Dividends     CG  Capital Gains
#   ROC Return of Capital      CP  Cash Payment (merger or liquidation)
CASH_DISTYPES = frozenset({"CD", "SD", "CG", "ROC", "CP"})

# A CP row whose DisFacPr is between -1 and 0 bought back only that part of each
# share, so its cash counts only for that part (task 7).
BUYBACK_DISTYPES = frozenset({"CP"})

# Paid in other securities (spin-off, merger shares, rights). Their value is
# not in this data, so a return on such a day cannot be rebuilt from prices
# and cash: the task 7 check lists those days as 'cant_rebuild'.
SECURITY_PAYMENT_DISTYPES = frozenset({"SP"})

# ---- ordinary common shares (replaces legacy shrcd in (10, 11)) --------------
# CRSP split the old share code into five fields. Common shares of
# US-incorporated operating companies are:
COMMON_SHARE_FIELDS = {
    "sharetype": frozenset({"NS"}),             # no special share type
    "securitytype": frozenset({"EQTY"}),        # equity
    "securitysubtype": frozenset({"COM"}),      # common
    "usincflg": frozenset({"Y"}),               # incorporated in the US
    "issuertype": frozenset({"ACOR", "CORP"}),  # (assumed) corporation; not REIT
}

# ---- what kind of delisting (replaces legacy dlstcd ranges) ------------------
# CRSP split the old 3-digit DLSTCD into DelActionType, DelStatusType,
# DelReasonType and DelPaymentType. DelActionType carries the old hundreds
# digit. The old-range column is read from the code names; CRSP's cross
# reference says only that the field was split, with no value-level table.
#
#   DelActionType  CRSP meaning   old DLSTCD  treated as
#   MER            Merger         200s        bought or merged
#   GEX            Exchange       300s        bought or merged  (holders get
#                                                                another security)
#   GLI            Liquidation    400s        dropped or shut down
#   GDR            Dropped        500s        dropped or shut down
#   LOS, other     Lost Source    -           not mapped: the pipeline stops
#
# The old 600s (expirations) and 900s (domestic to foreign) have no separate
# CIZ action type.
DELIST_MERGED_ACTIONS = frozenset({"MER", "GEX"})
DELIST_DROPPED_ACTIONS = frozenset({"GLI", "GDR"})
