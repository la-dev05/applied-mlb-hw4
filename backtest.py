"""backtest.py: historical replicas of the three evaluation tests, using only 2025 data.

Fold A (decision 2025-09-02): holdings filed by then (Q1, Q2 2025); cold-start = IPOs listed 2025-07-01..09-30,
          outcomes at 2025-09-30.  Test-3 analogue: stocks trading at 2025-06-30 not held then, outcome Dec 2025.
Fold B (decision 2025-12-01): holdings filed by then (Q1-Q3); cold-start = IPOs listed 2025-10-01..12-31,
          outcomes at 2025-12-31 (Test 1/2 only).
`build(asof, cold_ids)` must return (stock_df, manager_df) of vectors using only info public at `asof`.
"""
import itertools

import numpy as np
import pandas as pd

H = pd.read_csv("data/holdings.csv")
F = pd.read_csv("data/filings.csv")
C = pd.read_csv("data/companies.csv")


def auc(score, y):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cosmat(S, M):
    S = S / np.linalg.norm(S, axis=1, keepdims=True)
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    return S @ M.T


def test12(S, M, cold, q):
    filers = F[F.quarter_end == q].manager_id.unique()
    held = H[(H.quarter_end == q) & H.stock_id.isin(cold)]
    cos = pd.DataFrame(cosmat(S.loc[cold].to_numpy(), M.loc[filers].to_numpy()), index=cold, columns=filers)
    a, holders = [], {}
    for s in cold:
        y = np.isin(filers, held[held.stock_id == s].manager_id)
        if y.sum() >= 3:
            a.append(auc(cos.loc[s].to_numpy(), y)); holders[s] = set(filers[y])
    t2 = []
    for A, B in itertools.combinations(holders, 2):
        ia = holders[A] - holders[B]; jb = holders[B] - holders[A]
        if not ia or not jb:
            continue
        ca, cb = cos.loc[A], cos.loc[B]
        sc = []
        for i in ia:
            for j in jb:
                d = ca[i] + cb[j] - cb[i] - ca[j]
                sc.append(1.0 if d > 1e-12 else 0.5 if abs(d) <= 1e-12 else 0.0)
        t2.append(np.mean(sc))
    return np.nanmean(a), np.mean(t2), len(a)


def test3(S, M, q0, q1, trading):
    filers = F[F.quarter_end == q1].manager_id.unique()
    h0 = H[H.quarter_end == q0]; h1 = H[H.quarter_end == q1]
    pop = h0.groupby("stock_id").manager_id.nunique().reindex(trading).fillna(0)
    held0 = set(zip(h0.manager_id, h0.stock_id)); held1 = set(zip(h1.manager_id, h1.stock_id))
    newh = pd.Series({s: sum((m, s) in held1 and (m, s) not in held0 for m in filers) for s in trading})
    stocks = [s for s in trading if newh[s] >= 3]
    grp = pd.qcut(pop[stocks].rank(method="first"), 4, labels=False)
    cos = pd.DataFrame(cosmat(S.loc[stocks].to_numpy(), M.loc[filers].to_numpy()), index=stocks, columns=filers)
    res = []
    for m in filers:
        cand = [s for s in stocks if (m, s) not in held0]
        ga = []
        for g in range(4):
            cs = [s for s in cand if grp[s] == g]
            if len(cs) < 3:
                continue
            y = np.array([(m, s) in held1 for s in cs])
            v = auc(cos.loc[cs, m].to_numpy(), y)
            if not np.isnan(v):
                ga.append(v)
        if ga:
            res.append(np.mean(ga))
    return np.mean(res)


def lst(lo, hi):
    c = C[C.status != "established"]
    return c[(c.listing_date >= lo) & (c.listing_date <= hi)].stock_id.tolist()


def run(build, verbose=True):
    out = {}
    coldA = lst("2025-07-01", "2025-09-30")
    S, M = build("2025-09-02", coldA)
    t1a, t2a, na = test12(S, M, coldA, "2025-09-30")
    trading = C[C.status == "established"].stock_id.tolist()
    t3 = test3(S, M, "2025-06-30", "2025-12-31", trading)
    coldB = lst("2025-10-01", "2025-12-31")
    S, M = build("2025-12-01", coldB)
    t1b, t2b, nb = test12(S, M, coldB, "2025-12-31")
    out = dict(t1A=t1a, t2A=t2a, nA=na, t1B=t1b, t2B=t2b, nB=nb, t3=t3,
               score=np.mean([(t1a + t1b) / 2, (t2a + t2b) / 2, t3]))
    if verbose:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()})
    return out
