# HW4 answers

## 1. AUC and ranks

AUC is the Mann–Whitney statistic, the share of (holder, non-holder) pairs where the holder's cosine is higher. It only compares cosines, so any increasing transformation of them leaves it unchanged. A non-rank statistic is the log-loss (or Brier score) of a calibrated probability p = σ(a·cos + b). It tells you whether a cosine of 0.4 means a 10% or a 60% chance of holding, which sets how many calls to budget. It misleads when the base rate shifts (a hot IPO quarter): a model that ranks perfectly can still score badly because its 2025 calibration no longer holds.

## 2. Objective, missing holdings, 16 dimensions

I minimise weighted cross-entropy on the cosine itself:
L = Σ_{i,s observable} w_is·BCE(y_is, σ(a·cos(u_i, W x_s + z_s) + b_s)) + 0.2·mean_s‖z_s‖² + 10⁻³‖W‖².
Here y_is = 1 if *i* reported *s* in any public quarter; positive weights are 1 for the latest quarter and 0.5 for earlier ones. I then average five restarts' cosine matrices and distil them to 16 dimensions. A missing holding is an explicit negative (weight 1), not unobserved, which is over-pessimistic: absence may be ignorance, mandate or price. With 16 dimensions, fine sub-industry distinctions, investor style nuances and the 1,024-dimensional text detail are compressed away.

## 3. Identical stock vectors

Yes, it could still do respectably on Test 1. With one stock vector v, every listing ranks investors by cos(uᵢ, v), a single "appetite for new listings" ordering. That ordering is genuinely predictive: some funds buy many IPOs and most buy none. On Test 2, cos(i,A)+cos(j,B) equals cos(i,B)+cos(j,A) for every comparison, so every comparison ties and the score is exactly 0.5. So a high Test 1 score can come from investor activity alone and says little about whether the model knows which investor suits which company. That needs Test 2, or Test 1 measured after removing each investor's base rate.

## 4. Other business decisions

(a) **Index/ETF and peer-group construction or M&A screening.** Stocks that sit close together are owned by the same people, which is a revealed-preference notion of "comparable" that complements SIC codes. Before trusting it I'd want evidence that embedding neighbours predict return co-movement or deal outcomes out of sample. (b) **Investor-relations targeting / shareholder-activism defence.** A listed company could rank investors that look like its holders but don't own it, or check how its register would react to a strategy shift. I'd want a test showing that contacted top-ranked investors actually initiate positions more often than a randomised control list.

## 5. Why reported holdings may mislead

(1) 13F shows long US equity only, quarterly, up to 45 days late. Trades between quarter-ends, shorts and hedges are invisible, so a reported position can be a hedge leg or an already-reversed trade. (2) Positions can come from mechanics rather than conviction: IPO allocations given for relationships, index or benchmark constraints, client-directed accounts, or a tiny residual stake. Small funds may be unable to buy illiquid microcaps. A better test would weight outcomes by position size relative to portfolio, or use bookbuilding data (IPO order books, indications of interest) and meeting logs from the bank's own records.

## 6. If every bank used it

The advantage would shrink. Public 13F data and the same model class yield similar call lists, so the edge goes to proprietary signals (order-book history, meetings, feedback) and to execution. The best-ranked investors would be crowded with pitches. Banks might then target the second tier to differentiate, and companies might shape prospectus language to land near popular investor clusters. Investors could learn that looking similar to hot names wins allocations and hold token positions to signal it. Reported holdings would get noisier and lose informational value (a Goodhart effect). IPO books could become more concentrated and herd-like.
