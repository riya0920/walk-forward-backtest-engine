"""Links CRSP stocks to SEC company numbers (CIK), and finds companies new to the market.

CRSP has no SEC number. Compustat's company table on WRDS does, and it shares the CUSIP
with CRSP. So the link is made on an official number, not on names. The table covers
companies that have left the market too, which today's SEC ticker list does not.

Licensed data: the tables stay under data/live/, which git ignores.
"""
from __future__ import annotations

import pandas as pd

# In plain words: every CUSIP a stock had or has, from CRSP.
CRSP_SQL = """
    select distinct permno, permco, cusip9, hdrcusip9 from crsp.stksecurityinfohist
    where secinfoenddt >= '{since}'
"""
# In plain words: every security of a company that has an SEC number, from Compustat:
# its symbol, CUSIP and kind, the exchange, and where the company is incorporated.
COMPANY_SQL = """
    select s.gvkey || s.iid as security, s.tic, s.cusip, s.tpci, s.exchg, s.dldtei, c.cik, c.conm, c.fic, c.sic
    from comp.security s join comp.company c using (gvkey)
    where c.cik is not null and s.tic is not null
"""
EXCHANGES = (11, 12, 14)        # NYSE, NYSE American, Nasdaq
COMMON = "0"                    # Compustat's code for a common share
SYMBOL = r"[A-Z]+(\.[A-Z])?"     # Compustat marks retired shares with a number (ANE.2)
REAL_ESTATE_TRUST = "6798"      # industry code: CRSP's list leaves these out too

# Found by hand. The first three got a new SEC number in 2026 and the table has only that
# one; their older reports are under these. The table does not list Liberty's shares.
MORE_SEC_NUMBERS = {11850: 34088,       # permno: SEC number. Exxon Mobil
                    52038: 96021,       # Sysco
                    89395: 1115055,     # Pinnacle Financial
                    14811: 1560385}     # Liberty Media (Formula One)


def download(db, since: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    crsp = db.raw_sql(CRSP_SQL.format(since=since))
    company = db.raw_sql(COMPANY_SQL)
    for c in ("permno", "permco"):
        crsp[c] = crsp[c].astype(int)
    company["cik"] = company["cik"].astype(int)
    return crsp, company


def _cusips(crsp: pd.DataFrame) -> pd.DataFrame:
    """permno, cusip: without the 9th character, which only checks the others."""
    both = pd.concat([crsp[["permno", c]].set_axis(["permno", "cusip"], axis=1)
                      for c in ("cusip9", "hdrcusip9")]).dropna()
    return both.assign(cusip=both["cusip"].str[:8]).drop_duplicates()


def link(crsp: pd.DataFrame, company: pd.DataFrame, symbols: pd.DataFrame) -> pd.DataFrame:
    """permno, cik: every SEC number of each stock in `symbols` (permno, symbol).

    By CUSIP first. A stock whose CUSIP has changed since is found by its symbol, and
    one that is still missing takes the number of its company's other share class."""
    named = company.dropna(subset=["cusip"]).assign(cusip=lambda d: d["cusip"].str[:8])
    out = _cusips(crsp).merge(named[["cusip", "cik"]], on="cusip")[["permno", "cik"]]
    out = out[out["permno"].isin(symbols["permno"])]
    rest = symbols[~symbols["permno"].isin(out["permno"])]
    trading = company[company["exchg"].isin(EXCHANGES) & company["dldtei"].isna()]
    by_symbol = rest.merge(trading, left_on="symbol", right_on="tic")[["permno", "cik"]]
    more = pd.DataFrame(MORE_SEC_NUMBERS.items(), columns=["permno", "cik"])
    more = more[more["permno"].isin(symbols["permno"])]
    out = pd.concat([out, by_symbol, more]).astype(int)
    company_of = crsp.drop_duplicates("permno").set_index("permno")["permco"]
    rest = symbols.loc[~symbols["permno"].isin(out["permno"]), ["permno"]]
    rest = rest.assign(permco=rest["permno"].map(company_of)).merge(
        out.assign(permco=out["permno"].map(company_of))[["permco", "cik"]], on="permco")
    return pd.concat([out, rest[["permno", "cik"]]]).drop_duplicates(ignore_index=True).astype(int)


def maybe_new(company: pd.DataFrame, known: pd.DataFrame, used_symbols, since) -> pd.DataFrame:
    """Ordinary shares of US companies that CRSP did not know: security, tic, cik, conm. Most of
    them never traded in the period, so their prices decide which are really new.

    `known`: the CRSP rows of the stocks already there. A stock is one of them by its
    CUSIP, not by its SEC number: a merged company can take over an old number."""
    c = company
    keep = (c["tpci"].eq(COMMON) & c["exchg"].isin(EXCHANGES) & c["fic"].eq("USA")
            & c["sic"].ne(REAL_ESTATE_TRUST) & ~c["cusip"].str[:8].isin(_cusips(known)["cusip"])
            & ~c["tic"].isin(set(used_symbols)) & c["tic"].str.fullmatch(SYMBOL)
            & (c["dldtei"].isna() | (pd.to_datetime(c["dldtei"]) >= pd.Timestamp(since))))
    return c.loc[keep, ["security", "tic", "cik", "conm"]].drop_duplicates("tic").reset_index(drop=True)


def crsp_numbers(new: pd.DataFrame, company: pd.DataFrame, crsp: pd.DataFrame) -> pd.Series:
    """The real permno of each new company (by its temporary one), once CRSP has it."""
    cusip = company.drop_duplicates("security").set_index("security")["cusip"].str[:8]
    real = _cusips(crsp).drop_duplicates("cusip").set_index("cusip")["permno"]
    return new.set_index("permno")["security"].map(cusip).map(real).astype("Int64").rename("permno_crsp")
