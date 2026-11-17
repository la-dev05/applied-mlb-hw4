"""fetch_edgar.py: download SIC codes and filing text from SEC EDGAR (online step).

For every stock in data/companies.csv:
  * SIC code / description from https://data.sec.gov/submissions/CIK##########.json
  * a dated text document:
      - IPOs (2025H2, 2026): the latest S-1/F-1 (or amendment) filed strictly BEFORE the listing date
      - established stocks: the latest 10-K / 20-F / 40-F filed before 2025-07-01 (usable in every backtest fold)
Raw HTML is cached in edgar_cache/ (not part of the submission); build_external.py turns it into external.parquet.
"""
import json
import os
import time

import pandas as pd
import requests

UA = "Lakshya Gupta lakshya.gupta.ug24@plaksha.edu.in"
HDR = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}
CACHE = "edgar_cache"
CUTOFF = "2025-07-01"  # annual report public before the earliest backtest decision date (also < 2026-03-02)
os.makedirs(CACHE, exist_ok=True)

_last = [0.0]


def get(url):
    wait = 0.15 - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    for attempt in range(4):
        r = requests.get(url, headers=HDR, timeout=60)
        _last[0] = time.time()
        if r.status_code == 200:
            return r
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()


def submissions(cik):
    p = os.path.join(CACHE, f"sub_{cik}.json")
    if not os.path.exists(p):
        r = get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
        open(p, "w").write(r.text)
    return json.load(open(p))


def all_filings(sub, older=False):
    rec = pd.DataFrame(sub["filings"]["recent"])
    frames = [rec]
    for f in (sub["filings"].get("files", []) if older else []):
        p = os.path.join(CACHE, f["name"])
        if not os.path.exists(p):
            open(p, "w").write(get("https://data.sec.gov/submissions/" + f["name"]).text)
        frames.append(pd.DataFrame(json.load(open(p))))
    return pd.concat(frames, ignore_index=True)


IPO_FORMS = ["S-1", "S-1/A", "F-1", "F-1/A"]
ANNUAL_FORMS = ["10-K", "20-F", "40-F", "10-K/A", "20-F/A"]


def pick(fl, forms, before):
    d = fl[fl["form"].isin(forms) & (fl["filingDate"] < before)].copy()
    if d.empty:
        return None
    # prefer the original annual form over amendments; for IPOs the latest pre-listing version
    d["amend"] = d["form"].str.endswith("/A")
    d = d.sort_values(["amend", "filingDate"], ascending=[True, False]) if forms is ANNUAL_FORMS \
        else d.sort_values("filingDate", ascending=False)
    return d.iloc[0]


def main():
    comp = pd.read_csv("data/companies.csv", dtype=str)
    rows = []
    for _, c in comp.iterrows():
        sub = submissions(c.sec_cik)
        fl = all_filings(sub)
        if c.status == "established" and pick(fl, ANNUAL_FORMS, CUTOFF) is None:
            fl = all_filings(sub, older=True)
        if c.status == "established":
            f = pick(fl, ANNUAL_FORMS, CUTOFF)
        else:
            f = pick(fl, IPO_FORMS, c.listing_date)
            if f is None:  # fall back to any registration-type doc before listing
                f = pick(fl, IPO_FORMS + ["424B4", "424B1", "DRS", "DRS/A"], c.listing_date)
        row = dict(stock_id=c.stock_id, sic=sub.get("sic", ""), sic_desc=sub.get("sicDescription", ""),
                   state_inc=sub.get("stateOfIncorporation", ""), form=None, filing_date=None, url=None)
        if f is not None:
            if c.status != "established" and int(f["size"]) < 2_000_000:
                # a short amendment (cover page / exhibits only): use the latest full-size registration statement
                cands = fl[fl["form"].isin(IPO_FORMS) & (fl["filingDate"] < c.listing_date)]
                cands = cands[cands["size"].astype(int) >= 2_000_000].sort_values("filingDate", ascending=False)
                if len(cands):
                    f = cands.iloc[0]
            acc = f["accessionNumber"].replace("-", "")
            url = f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/{acc}/{f['primaryDocument']}"
            p = os.path.join(CACHE, f"doc_{c.stock_id}.html")
            pa = p + ".acc"
            if not os.path.exists(p) or not os.path.exists(pa) or open(pa).read() != acc:
                open(p, "wb").write(get(url).content)
                open(pa, "w").write(acc)
            row.update(form=f["form"], filing_date=f["filingDate"], url=url)
        rows.append(row)
        print(c.stock_id, c.ticker, row["sic"], row["form"], row["filing_date"], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(CACHE, "index.csv"), index=False)


if __name__ == "__main__":
    main()
