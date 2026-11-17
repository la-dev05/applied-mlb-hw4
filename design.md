# Design: one cosine space for investors and stocks

## Data and cutoffs

**Holdings.** I use only 13F rows with `filing_date` ≤ 2026-03-02 (all four 2025 quarters). Relevance of investor *i* for stock *s* is 1 if held at the latest public quarter, otherwise 0.5^lag for the latest earlier quarter it was held, otherwise 0.

**External data** (`external.parquet`, built by `fetch_edgar.py` and `build_external.py`):
- **SIC code** from EDGAR's submissions API, merged into 21 industry buckets.
- **One dated filing per stock.** Each listing gets its latest S-1/F-1 filed strictly before its listing date, or the latest full registration statement if that amendment is only a cover page; every date was checked. Each established stock gets its last 10-K/20-F filed before 2025-07-01, so the same text is legitimate in every backtest fold.
- **Text embedding** from e5-large-v2 (pinned revision, run locally): the mean of chunk embeddings of a ~1,500-word business-overview excerpt plus 12 chunks spread across the filing. Names are masked as "the Company"; the model only embeds filing text and is never asked about a company.

## Model

Each investor gets a free **u_i** ∈ ℝ¹⁶. Each stock gets **v_s = W x_s + z_s**:
- **x_s** = [16 principal components of the e5 embedding, SIC-bucket one-hots, new-listing flag, 1];
- **z_s** is a free holdings-based correction, zero for any stock with no public holdings.

A 2026 listing is therefore exactly W x_s: the content map learned on 2025 listings that do have holders.

**Training.** I minimise weighted binary cross-entropy of σ(a·cos(u_i, v_s) + b_s) against "held" (positives weighted by recency), plus 0.2·mean‖z‖² + 10⁻³‖W‖². The per-stock bias b_s is used in training only. Optimisation is full-batch Adam, 600 steps. The PCA and SIC vocabulary are fitted only on stocks public at the decision date.

**Why this shape.**
- **Cosine in training.** The bank uses only cosine, so I train on cosine itself.
- **IPO appetite (Test 1).** The new-listing flag creates a "new issue" direction. Investors who bought 2025 listings align with it, so their IPO appetite lives inside the normalised vectors.
- **Matching (Test 2).** Text and SIC carry sector and business model, which tell listings apart.
- **New buyers (Test 3).** z_s carries collaborative filtering for traded stocks, and earlier-quarter holdings nudge investors toward names they used to own.

**Variance control.** I average five random restarts at the level of the 197×200 cosine matrix. Least-squares distillation, initialised from its truncated SVD, compresses the average back to 16 dimensions (cosine correlation with the average 0.998). `make_vectors.py` is single-threaded and bit-reproducible.

## Testing on 2025 replicas

`backtest.py` refits everything, PCA included, using only information public at each simulated date.
- **Fold A** (decision 2025-09-02): investors for Jul–Sep listings, judged at 30 Sep (16 scorable listings). Its Test 3 replica: which June-unheld stocks were newly held in December, AUC within popularity quartiles.
- **Fold B** (decision 2025-12-01): Oct–Dec listings, judged at 31 Dec (6 listings). It mirrors the real task, where earlier listings' holders are in training; fold A has no earlier IPOs to learn from.

| variant (3-seed mean) | T1 A | T2 A | T1 B | T2 B | T3 | mean |
|---|---|---|---|---|---|---|
| investor breadth only (Dec-2025 counts) | .59 | .50 | .54 | .50 | .48 | .52 |
| holdings + SIC | .49 | .63 | .83 | .67 | .60 | .64 |
| + e5 text | .57 | .66 | .85 | .86 | .60 | .69 |
| bge instead of e5 | .53 | .59 | .80 | .79 | .59 | .65 |
| text, no SIC | .56 | .65 | .81 | .76 | .59 | .66 |
| **final: 5-seed ensemble, λ_z = 0.2** | **.58** | **.68** | **.86** | **.85** | **.62** | **.70** |

Seeds alone move single runs by ±0.03, and fold B has only six listings. I therefore kept only large or consistent gains: text, e5 over bge, SIC, and the ensemble. Negative weighting, IPO up-weighting, decay 0.8 and the W penalty stayed within noise, so I kept simple defaults.

## Reaching 16 dimensions

Sixteen is required. To check that the model needs them, I trained at rank 4 and 8, zero-padded to 16: backtest means were 0.66 and 0.69, against 0.70. Test 2 (sector matching) lost most at low rank. For the text input, 16 principal components beat 8, 12, 20 and 32; wider inputs overfit.

## Limits

- Labels ignore position size.
- Cold-start without earlier IPOs to learn from is weak (fold A, T1 ≈ 0.58).
- SIC codes are current EDGAR values; they are assigned at registration and rarely change.
