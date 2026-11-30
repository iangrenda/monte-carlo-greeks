# Phase 9: do volatility forecasts improve delta hedging?

**Research only; not investment advice.** Option prices here are synthetic (Black–Scholes at
the VIX) on real S&P 500 paths; no option was traded.

## 1. Why this question

Phase 8 showed that no forecast predicts *realised minus implied* variance, so forecasts give
no edge in the level of option prices. A forecast might still improve a **decision**. A dealer
who sells an option at the market's implied volatility and delta-hedges it cannot change the
expected profit, but the volatility used to compute Delta changes the *variance* of the hedged
result. This is the forecast-to-decision question of Professor Xin's paper, asked in a
financial setting.

## 2. Theory

Hold the Black–Scholes Delta computed at a volatility s (r = q = 0). Expanding each
close-to-close interval to second order gives

  P&L ≈ [V(σ_premium) − V(s)]_entry + Σ_i ½ Γ_i(s) S_i² (s² Δt_i − (ΔS_i/S_i)²).

* **If the true volatility were constant and known**, hedging at it leaves only discretisation
  noise. On simulated constant-volatility paths this holds (`tests/test_hedging.py`): hedging at
  the true σ gives SD 0.53 versus 0.76 and 0.63 at σ 40% too low or too high.
* **Two things limit any gain.**
  1. With 21 daily rebalances, discretisation error is a large share of the variance.
  2. Real volatility varies from window to window.

## 3. Design

Protocol `configs/phase9_hedging.json`, frozen in `510f65a` before any hedging result was
computed. Script `scripts/phase9_hedging_study.py`.

* **Trade.** Every trading day from 2019-01-02, sell one at-the-money European call that
  expires at the last close within 30 calendar days. The premium is Black–Scholes at the VIX.
  Hedge daily at the close with a futures-like instrument; the call is cash-settled at expiry.
* **Costs.** 1 basis point of notional per unit traded; 0 and 5 bp as sensitivity.
* **Volatility used for Delta.**
  * implied at entry (fixed);
  * implied updated daily;
  * EWMA, GARCH(1,1), HAR and Chronos-2 + VIX forecasts (the 21-day forecast scaled to the
    remaining life);
  * a "realised oracle" using the realised volatility of the remaining days.
* **Sample.** 1,954 trades: 1,239 development, 696 holdout (from 2024-01-01), 19 purged.
* **Inference.** Block-bootstrap variance ratios (block 21) with Holm correction.

## 4. Pre-registered results (holdout, 1 bp)

| Volatility used for Delta | SD of P&L (bp of notional) | Variance vs implied-at-entry [95% CI] | Mean P&L (bp) | 5% CVaR (bp) |
|---|---|---|---|---|
| no hedge | 229.4 | — | −25.1 | −650.9 |
| **implied at entry** | **52.5** | 1 | 38.1 | **−120.2** |
| implied, daily | 55.3 | 1.11 | 41.8 | −128.7 |
| EWMA | 60.0 | 1.31 [0.98, 1.62] | 34.8 | −154.1 |
| GARCH | 59.6 | 1.29 [0.95, 1.57] | 37.0 | −151.2 |
| HAR | 59.4 | 1.28 [0.95, 1.51] | 36.5 | −151.9 |
| Chronos-2 + VIX | 59.1 | 1.27 [0.96, 1.53] | 37.8 | −149.8 |
| remaining-window realised (pre-registered "oracle") | 67.8 | 1.67 | 39.8 | −183.8 |

* **G1 (hedging works): passes.** Every hedge cuts the SD to 23–30% of the unhedged value.
* **G2 (a forecast beats implied-at-entry): fails.** The forecasts are worse, not better
  (Holm p = 1.0 for all four). In the development period they are significantly worse:
  variance ratios 1.18 (HAR) to 1.79 (Chronos-2 + VIX), every interval above 1.
* **G3 (a forecast beats implied-updated-daily): fails** (ratios 1.14–1.18 in the holdout).
* **G4 (Chronos-2 + VIX vs GARCH): no difference** (ratio 0.98, two-sided p = 0.80).
* **G5: not interpretable.** The pre-registered oracle was a design error: near expiry its
  volatility comes from one or two squared returns, so its Delta jumps erratically exactly
  when gamma is largest. It is *worse* than every rule, so a "share of the gap closed" has no
  meaning. Reported, not reinterpreted.
* **Cost sensitivity.** Results are essentially unchanged at 0 and 5 bp; mean hedging cost is
  2.4–2.6 bp per trade at 1 bp, depending on the rule.

## 5. Exploratory diagnosis (post hoc; changes no verdict)

`results/phase9_hedging/study/exploratory/fixed_sigma_variants.json`. Volatility is fixed for
the whole trade:

| | holdout variance vs implied-at-entry [95% CI] | development |
|---|---|---|
| GARCH forecast fixed at entry | 0.99 [0.93, 1.12] | 1.04 [0.96, 1.20] |
| HAR fixed at entry | 1.04 [0.99, 1.12] | 0.99 [0.84, 1.20] |
| EWMA fixed at entry | 1.03 [0.95, 1.26] | 1.01 [0.89, 1.21] |
| Chronos-2 + VIX fixed at entry | 0.98 [0.90, 1.17] | 1.07 [0.85, 1.40] |
| realised volatility of the whole window (perfect foresight) | **1.50 [1.03, 1.84]** | **2.38 [1.11, 3.64]** |

1. **The level of the volatility barely matters; re-estimating it daily hurts.** Fixed at
   entry, every forecast hedges as well as the implied volatility. The pre-registered rules
   lost because daily re-estimation moves Delta without any price move. Those hedge trades are
   uncorrelated with the next return and only add variance. The daily-updated VIX shows the
   same effect, more mildly.
2. **Perfect volatility foresight makes the hedge *worse*.** With s equal to the window's
   realised volatility, the first term of the formula in §2 turns each window's whole
   volatility surprise into P&L at the entry gamma. Hedging at the implied volatility pays
   for realised variance only through Γ along the actual path. Large moves carry the option
   away from the strike, where Γ is small, so crash-sized variance costs less.

   This is consistent with the known contrast between hedging at implied and at actual
   volatility (Ahmad & Wilmott 2005: a known final P&L when hedging at actual volatility,
   path-dependent P&L when hedging at implied); it is not a new result. The interpretation
   here is mine and was not separately tested.
3. **Rebalancing (G6, descriptive).** In the holdout, a 0.10 Delta band with the daily VIX
   lowered both the SD (55.3 → 50.4 bp) and the cost (2.41 → 2.00 bp) relative to daily
   rebalancing; a 0.20 band did the same for the forecast rules (≈ 59.5 → 55 bp). Rebalancing
   every 2 or 5 days raised the SD (64–68 bp). These are holdout observations without a test;
   choosing a band from them would be post hoc.

## 6. What this means

* Across Phases 7–9, volatility forecasts, Chronos-2 included:
  * did not beat GARCH at forecasting (Phase 7);
  * did not predict the variance premium (Phase 8);
  * did not improve delta hedging (Phase 9).
* For a seller who priced at the implied volatility, the lowest-variance simple hedge here is
  to **keep hedging at that implied volatility**, and to avoid trading on small Delta changes.
* **The lever that remains is how Delta should respond to price, not the volatility level.**
  Implied volatility rises when the index falls. A Delta that accounts for that correlation
  (the "minimum-variance delta" of Hull & White 2017) is the natural next, pre-registerable
  test on the same free data; see [Phase 9B](PHASE9B_RESULTS.md).

## 7. Limitations

* **The premium is synthetic:** Black–Scholes at the VIX. The VIX is usually above
  at-the-money implied volatility (skew), so seller mean P&L is overstated. Comparisons
  between hedging rules are unaffected, because the premium and payoff are common to all of
  them.
* **Simplified hedge:** no dividends, financing or futures basis; close-to-close hedging only.
* **Overlapping trades:** one index, daily overlapping trades (handled by the block
  bootstrap); 696 holdout trades ≈ 34 independent months.
* **One structure:** a single option type (an ATM 30-day call) and a single position (short).

## 8. Reproduce

```bash
HF_HUB_OFFLINE=1 ~/.venvs/chronos/Scripts/python scripts/phase9_hedging_study.py forecast
```

```bash
~/.venvs/mc-greeks/Scripts/python scripts/phase9_hedging_study.py run
```

```bash
~/.venvs/mc-greeks/Scripts/python scripts/phase9_hedging_study.py explore
```
