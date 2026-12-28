# Phase 9B: does a minimum-variance delta improve hedging?

**Research only; not investment advice.** Option prices are synthetic (Black–Scholes at the
VIX) on real S&P 500 paths, exactly as in [Phase 9](PHASE9_RESULTS.md). No option was traded.

## 1. Question

Phase 9 found that the *level* of volatility used in Delta hardly matters. What remains is
how Delta should respond to a price move when implied volatility moves with the index. When
the S&P 500 falls, the VIX tends to rise, so a call loses less than its Black–Scholes Delta
says. The **minimum-variance delta** of Hull & White (2017, *J. Banking & Finance* 82,
180–190) corrects for this. This phase tests a one-factor version of it on the same trades
as Phase 9.

## 2. Theory (a regression / projection argument)

Mark the call each day at C_t = BS(S_t, σ = VIX_t, T_rem). The premium is C_0 and the payoff
is C_n, so the hedged P&L of the short call is exactly a sum of daily errors:

  P&L = Σ_i e_i,  e_i = h_i ΔS_i − ΔC_i.

To first order, ΔC ≈ δ_BS ΔS + 𝒱 Δσ, where 𝒱 is vega. Write Δσ = β ΔS/S + ε, the population
regression of volatility changes on returns, with ε uncorrelated with ΔS. Then

  e_i ≈ (h − δ_BS − 𝒱β/S) ΔS − 𝒱 ε.

The h that minimises Var(e_i) is the least-squares coefficient of ΔC on ΔS:

  **h_MV = δ_BS + 𝒱 β / S.**

The leftover 𝒱ε is orthogonal to ΔS, so no index position can hedge it. If the daily errors
are roughly uncorrelated, minimising each Var(e_i) also minimises Var(Σ e_i). β is estimated
each day by OLS of ΔVIX/100 on the index return, over the past 500 trading days (at least
250) and with data up to that day only.

## 3. Design

* **Pre-registration.** Protocol `configs/phase9_mv_delta.json`, frozen in `6553177` before
  any result was computed. The script `scripts/phase9b_mv_delta_study.py` was
  plumbing-checked on a quick run without statistics (`c779c08`).
* **Trades.** The same 1,954 trades as Phase 9: 1,239 development, 696 holdout (from
  2024-01-01) and 19 purged. Hedges are rebalanced daily with a 1 bp cost; 0 and 5 bp are
  sensitivity cases.
* **Hedging rules.**

  | Rule | Holding h_t |
  |---|---|
  | `implied_entry` | δ_BS at VIX_entry |
  | `implied_current` | δ_BS at VIX_t |
  | `mv_current` | δ_BS(VIX_t) + 𝒱(VIX_t)·β_t/S_t |
  | `mv_entry` | δ_BS(VIX_entry) + 𝒱(VIX_entry)·β_t/S_t |
* **Inference.** Paired block bootstrap over entry dates (block 21, 2,000 resamples), with
  one-sided p-values for a variance ratio below 1. M2 and M3 are Holm-corrected together.
* **Sanity check.** The daily errors sum to the zero-cost terminal P&L for every trade (largest
  discrepancy 4 × 10⁻¹³ bp).

## 4. Pre-registered results (holdout, 1 bp)

| Rule | SD (bp) | Mean (bp) | 5% CVaR (bp) | Mean cost (bp) |
|---|---|---|---|---|
| implied at entry | 52.5 | 38.1 | −120.2 | 2.44 |
| implied, daily | 55.3 | 41.8 | −128.7 | 2.41 |
| **MV delta, daily VIX** | **50.3** | 29.7 | **−86.6** | 2.32 |
| MV delta, entry VIX | 50.4 | 26.6 | −88.4 | 2.32 |

| Test | Variance ratio [95% CI] | p (one-sided) | Holm p | Verdict |
|---|---|---|---|---|
| **M1** (primary): MV current vs implied current | 0.83 [0.59, 1.58] | 0.28 | — | **fails** |
| M2: MV current vs implied at entry | 0.92 [0.65, 1.59] | 0.39 | 0.77 | fails |
| M3: MV entry vs implied at entry | 0.92 [0.59, 1.84] | 0.42 | 0.77 | fails |

At 0 and 5 bp the ratios barely change (M1: 0.82 and 0.86; every p > 0.26).

**Verdict: the pre-registered hypotheses are not supported.** The point estimates favour the
minimum-variance delta, but on 696 overlapping holdout trades (about 34 independent months) the
confidence intervals include ratios well above 1.

## 5. Descriptive results (M4, pre-registered as descriptive)

* **Development period.**
  * M1's ratio is 0.53 [0.37, 0.96] (one-sided p = 0.018).
  * M2's ratio is 0.70 (p = 0.06) and M3's is 0.66 (p = 0.09).
  * SD falls from 78.7 to 57.3 bp; CVaR improves from −188 to −121 bp.
  * The development period includes March 2020.
* **Hull–White's own metric, the mean squared daily hedging error, falls sharply.**

  | Comparison | Development | Holdout |
  |---|---|---|
  | MV current vs implied current | −40% | −46% |
  | MV entry vs implied at entry | −28% | −38% |

  This agrees in direction with Hull & White's finding of a substantial gain on this metric.
  Here, though, the "option price" is itself a function of the VIX, the same series that β is
  estimated from. The metric therefore partly measures how well the past β predicts the next
  VIX change, rather than how well real option prices are hedged.
* **β is stable in sign and large.**
  * β ranged from −1.85 to −0.71, with a mean of −1.34 in development and −1.39 in the
    holdout (fig9b_1).
  * In words, a 1% fall in the index came with a rise of about 1.4 VIX points.
  * The adjustment lowers the average holding by **0.083–0.089** index units per call.

## 6. Exploratory diagnosis (post hoc; changes no verdict)

The diagnosis script is `scripts/phase9b_explore.py`; its output is
`results/phase9_mv_delta/study/exploratory/diagnosis.json`. It asks why a 40–46% fall in the
daily errors becomes only a 17% fall (in the holdout) in the variance of the terminal P&L.

1. **Over a whole trade the adjustment works like a static under-hedge.**
   * Regress the P&L difference (MV current − implied current) on the window's index return.
     The slope is −0.09 in both periods (R² 0.70–0.72), equal to the average adjustment.
   * So, at the terminal horizon, 70% of what the MV delta changes is explained by holding
     about 0.09 fewer index units.
2. **The per-period argument does not add up.**
   * For the MV rules, the mean squared terminal P&L is 1.16–1.22 times the mean sum of
     squared daily errors in the holdout; for the Black–Scholes rules it is about 0.93.
   * The persistent under-hedge makes the daily errors positively correlated, so they
     accumulate across the window instead of cancelling. Section 2 assumed they are roughly
     uncorrelated.
3. **The under-hedge costs mean P&L in a rising market.**
   * The mean falls by 9 bp (development) and 12 bp (holdout); the index rose 1.2–1.4% per
     window on average.
   * In return, the left tail is thinner (holdout CVaR −129 → −87 bp), because holding less
     of the index helps when it falls sharply.
   * This is a variance/tail-for-mean trade-off, not a free improvement.

## 7. What this means

* **The theory works on the metric it optimises.** Daily hedging errors fall by about 40%,
  out of sample, using only past data.
* **Over a 30-day horizon the benefit is not statistically established.**
  * The holdout point estimate is a 17% variance cut and a better tail, but the confidence
    interval runs from −41% to +58%.
  * The development period shows a significant cut, but development was not the pre-registered
    test.
* **Part of the effect is directional.** It lowers mean P&L when the market rises.
* **Phases 7–9B together.** Forecasting volatility did not help. Modelling *how volatility
  co-moves with price* is the one idea here with consistent, though not yet significant,
  out-of-sample support. Separating its hedging value from its directional effect would need
  real option prices and a longer holdout.

## 8. Limitations

* **Synthetic marks.** The option is marked at Black–Scholes(VIX). The VIX is a 30-day
  variance-swap rate, not at-the-money implied volatility, and the real at-the-money skew
  dynamics differ. Hull & White fit a quadratic in Delta to real option prices; that needs an
  option-price panel (Phase 8 data notes).
* **One factor.** A single β for all moneyness and maturities, and a linear-in-return volatility
  response.
* **Small sample.** One index and overlapping daily trades. The holdout has about 34 independent
  months, so the confidence intervals are wide.
* **Simplified hedge.** Same as Phase 9: no dividends, financing or basis; close-to-close only.

## 9. Reproduce

```bash
~/.venvs/mc-greeks/Scripts/python scripts/phase9b_mv_delta_study.py
```

```bash
~/.venvs/mc-greeks/Scripts/python scripts/phase9b_explore.py
```
