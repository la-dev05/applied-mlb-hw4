"""make_vectors.py: reproduce stocks.csv and managers.csv offline from data/ and external.parquet.

Usage:  python make_vectors.py        (needs numpy, pandas, pyarrow, torch; runs on CPU in about a minute)

Model (see design.md):
  score(i, s) = sigmoid(a * cos(u_i, v_s) + b_s) during training; the bank uses cos(u_i, v_s) only.
  v_s = W x_s + z_s, where x_s = [16 PCs of the e5-large-v2 filing embedding, SIC-bucket one-hots,
        new-listing flag, 1] and z_s is a free holdings-based offset (0 for a stock with no public holdings).
  Loss = weighted BCE over (investor, stock) pairs public at the decision date (2026-03-02)
         + 0.2 * mean |z_s|^2 + 1e-3 * |W|^2.
  Five random restarts are averaged at the cosine level and distilled back to 16 dimensions.
"""
import numpy as np
import pandas as pd
import torch

DATA = "data"
K = 16


def load():
    H = pd.read_csv(f"{DATA}/holdings.csv")
    F = pd.read_csv(f"{DATA}/filings.csv")
    C = pd.read_csv(f"{DATA}/companies.csv")
    M = pd.read_csv(f"{DATA}/manager_info.csv")
    X = pd.read_parquet("external.parquet")
    return H, F, C, M, X


def sic_group(sic):
    """Coarse industry buckets from the SIC code (2-digit major groups merged into ~20 buckets)."""
    try:
        s = int(sic)
    except (TypeError, ValueError):
        return "unknown"
    d2 = s // 100
    if s in (3720, 3721, 3724, 3728, 3760, 3761, 3812):
        return "aero_defense"
    if s in (3711, 3714, 3716, 3713):
        return "autos"
    if s in (6770,):
        return "blank_check"
    if d2 in (28,) and s in (2834, 2835, 2836):
        return "pharma_bio"
    if d2 == 28:
        return "chemicals"
    if d2 == 38 or s == 8071 or s == 8731:
        return "medtech_labs"
    if d2 in (80, 83):
        return "health_services"
    if d2 in (35, 36) and s in (3570, 3571, 3572, 3576, 3577, 3578):
        return "computers"
    if d2 == 36 and s in (3674, 3672, 3670, 3679):
        return "semis"
    if d2 in (35, 36, 34, 33, 30, 32, 37) and s not in (3711, 3714, 3716):
        return "industrial_mfg"
    if d2 == 73:
        return "software_internet"
    if d2 == 48:
        return "telecom_media"
    if d2 == 49:
        return "utilities_energy_infra"
    if d2 in (13, 29, 10, 12, 14):
        return "energy_mining"
    if d2 in (60, 61, 62):
        return "banks_brokers"
    if d2 in (63, 64):
        return "insurance"
    if d2 in (65, 67):
        return "real_estate_holding"
    if d2 in (20, 21, 22, 23, 26, 27, 31, 39):
        return "consumer_goods"
    if d2 in (52, 53, 54, 56, 57, 58, 59, 50, 51):
        return "retail_wholesale"
    if d2 in (40, 41, 42, 44, 45, 47):
        return "transport"
    if d2 in (15, 16, 17, 24, 25):
        return "construction"
    if d2 in (70, 72, 75, 78, 79, 82, 87, 81, 76):
        return "services"
    return "other"


def content_features(C, X, fit_ids, n_pc=24, emb="e5"):
    """Content matrix for all stocks. PCA and scaling are fitted on `fit_ids` only (stocks public at the decision date)."""
    X = X.set_index("stock_id").loc[C.stock_id]
    E = X[[c for c in X.columns if c.startswith(emb + "_")]].to_numpy(np.float64)
    fit = np.isin(C.stock_id, fit_ids)
    mu = E[fit].mean(0)
    _, _, Vt = np.linalg.svd(E[fit] - mu, full_matrices=False)
    P = (E - mu) @ Vt[:n_pc].T
    P /= P[fit].std(0) + 1e-9
    groups = X.sic.map(sic_group).to_numpy()
    known = sorted(set(groups[fit]))
    G = np.stack([(groups == g).astype(float) for g in known], 1)
    newlist = (C.status != "established").to_numpy(float)[:, None]
    return np.hstack([P, G, newlist, np.ones((len(C), 1))]).astype(np.float32)


def targets(H, C, asof, stocks, managers, decay=0.5, ipo_first_only=False):
    """Observed relevance y_is in [0,1] and an 'observable' mask, from 13F reports public at `asof`.
    Latest public quarter counts 1, earlier quarters `decay`^lag; a stock is observable from its listing onwards."""
    h = H[H.filing_date <= asof]
    qs = sorted(h.quarter_end.unique())
    si = {s: k for k, s in enumerate(stocks)}
    mi = {m: k for k, m in enumerate(managers)}
    Y = np.zeros((len(managers), len(stocks)), np.float32)
    for lag, q in enumerate(reversed(qs)):
        hq = h[h.quarter_end == q]
        w = decay ** lag
        r = hq.manager_id.map(mi).to_numpy(); c = hq.stock_id.map(si).to_numpy()
        Y[r, c] = np.maximum(Y[r, c], w)
    return Y, qs


def fit(asof, cold, n_pc=24, emb="e5", decay=0.5, lam_z=0.05, lam_w=1e-3, neg_w=1.0, epochs=600, lr=0.03,
        a_init=8.0, seed=0, k=K, ipo_w=1.0, stock_bias=True, use_sic=True, use_text=True, return_model=False):
    H, F, C, M, X = load()
    torch.manual_seed(seed); np.random.seed(seed)
    stocks = C.stock_id.tolist(); managers = M.manager_id.tolist()
    listed = C.listing_date.fillna("1900-01-01")
    h_pub = H[H.filing_date <= asof]
    warm = sorted(set(h_pub.stock_id))
    # stocks whose content is usable when fitting: those listed / known by asof (and not in the cold set)
    fit_ids = [s for s, d in zip(stocks, listed) if d <= asof and s not in set(cold)]
    Xnp = content_features(C, X, fit_ids, n_pc, emb)
    nsic = Xnp.shape[1] - n_pc - 2
    keep = np.ones(Xnp.shape[1], bool)
    if not use_text:
        keep[:n_pc] = False
    if not use_sic:
        keep[n_pc:n_pc + nsic] = False
    Xc = torch.tensor(Xnp[:, keep])
    Y, qs = targets(H, C, asof, stocks, managers, decay)
    # observable pairs: manager filed for a public quarter, stock listed by the latest public quarter-end
    obs_s = np.array([s in set(warm) or (d <= qs[-1] and s in fit_ids) for s, d in zip(stocks, listed)])
    filed = F[F.filing_date <= asof].manager_id.unique()
    obs_m = np.isin(managers, filed)
    mask = torch.tensor(np.outer(obs_m, obs_s).astype(np.float32))
    Yt = torch.tensor(Y)
    warm_mask = torch.tensor(np.isin(stocks, warm).astype(np.float32))[:, None]

    nS, nF = Xc.shape
    W = torch.nn.Parameter(0.1 * torch.randn(nF, k))
    Z = torch.nn.Parameter(0.1 * torch.randn(nS, k))
    U = torch.nn.Parameter(0.1 * torch.randn(len(managers), k))
    bs = torch.nn.Parameter(torch.full((nS,), -3.0))
    loga = torch.nn.Parameter(torch.tensor(np.log(a_init), dtype=torch.float32))
    opt = torch.optim.Adam([W, Z, U, bs, loga], lr=lr)
    pos = (Yt > 0).float()
    colw = torch.tensor(np.where(C.status != "established", ipo_w, 1.0).astype(np.float32))[None, :]
    wts = mask * (pos * Yt + (1 - pos) * neg_w) * colw
    tgt = pos
    for ep in range(epochs):
        opt.zero_grad()
        V = Xc @ W + Z * warm_mask
        cos = torch.nn.functional.normalize(U, dim=1) @ torch.nn.functional.normalize(V, dim=1).T
        logit = loga.exp() * cos + (bs[None, :] if stock_bias else bs.mean())
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, tgt, weight=wts, reduction="sum") / wts.sum()
        loss = bce + lam_z * (Z * warm_mask).pow(2).sum() / warm_mask.sum() + lam_w * W.pow(2).sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        V = (Xc @ W + Z * warm_mask).numpy()
        Uv = U.detach().numpy()
    S = pd.DataFrame(V, index=stocks); Mg = pd.DataFrame(Uv, index=managers)
    if return_model:
        return S, Mg, dict(loss=float(loss), a=float(loga.exp()))
    return S, Mg


def cos_np(S, M):
    S = S / np.linalg.norm(S, axis=1, keepdims=True)
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    return S @ M.T


def distil(A, k=K, epochs=2000, lr=0.02, seed=0):
    """Find 16-d stock rows V and investor rows U whose cosine matrix best matches A (stocks x investors)
    in least squares; initialised from the truncated SVD of A."""
    torch.manual_seed(seed)
    Ua, s, Vt = np.linalg.svd(A, full_matrices=False)
    V = torch.nn.Parameter(torch.tensor(Ua[:, :k] * np.sqrt(s[:k]), dtype=torch.float32))
    U = torch.nn.Parameter(torch.tensor(Vt[:k].T * np.sqrt(s[:k]), dtype=torch.float32))
    At = torch.tensor(A, dtype=torch.float32)
    opt = torch.optim.Adam([V, U], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        c = torch.nn.functional.normalize(V, dim=1) @ torch.nn.functional.normalize(U, dim=1).T
        loss = (c - At).pow(2).mean()
        loss.backward(); opt.step()
    return V.detach().numpy(), U.detach().numpy(), float(loss)


def fit_ensemble(asof, cold, seeds=(0, 1, 2, 3, 4), **kw):
    """Average the cosine matrices of several random restarts, then distil back to 16 dimensions."""
    mats = []
    for s in seeds:
        S, M = fit(asof, cold, seed=s, **kw)
        mats.append(cos_np(S.to_numpy(), M.to_numpy()))
    A = np.mean(mats, 0)
    V, U, _ = distil(A)
    return pd.DataFrame(V, index=S.index), pd.DataFrame(U, index=M.index)


DECISION_DATE = "2026-03-02"      # holdings filed after this date are never used
CONFIG = dict(n_pc=16, lam_z=0.2)  # chosen on the 2025 backtests (backtest.py)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    C = pd.read_csv(f"{DATA}/companies.csv")
    cold = C.loc[C.status == "ipo_2026", "stock_id"].tolist()
    S, Mg = fit_ensemble(DECISION_DATE, cold, **CONFIG)
    cols = [f"d{j}" for j in range(1, K + 1)]
    S.columns = cols; Mg.columns = cols
    S.index.name = "stock_id"; Mg.index.name = "manager_id"
    S.round(8).to_csv("stocks.csv", float_format="%.8f")
    Mg.round(8).to_csv("managers.csv", float_format="%.8f")
    print("wrote stocks.csv", S.shape, "and managers.csv", Mg.shape)


if __name__ == "__main__":
    main()
