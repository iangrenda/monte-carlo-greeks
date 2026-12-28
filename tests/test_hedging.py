"""Phase 9: hedged short-call P&L (hand checks, agreement with the Phase 8 ledger, hedging theory)."""
import math

import numpy as np
import pytest

from mc_greeks import analytical
from mc_greeks import hedging as hg
from mc_greeks import options_backtest as ob
from mc_greeks.models import BlackScholesParams


def test_bs_call_matches_the_analytical_module_at_zero_rate():
    p = BlackScholesParams(100.0, 0.0, 0.2, 0.25)
    assert hg.bs_call(100.0, 103.0, 0.25, 0.2) == pytest.approx(analytical.call_price(p, 103.0), rel=1e-12)
    assert float(hg.bs_call_delta(100.0, 103.0, 0.25, 0.2)) == pytest.approx(analytical.call_delta(p, 103.0), rel=1e-12)


def test_hand_checked_two_day_hedge():
    # premium 3; hold 0.5 then 0.6 units; path 100 -> 102 -> 101; strike 100; cost 1 bp
    out = hg.short_call_pnl([100.0, 102.0, 101.0], 100.0, 3.0, [0.5, 0.6], cost=1e-4)
    gains = 0.5 * 2 + 0.6 * (-1)                                  # 0.4
    traded = 0.5 * 100 + 0.1 * 102 + 0.6 * 101                    # 121.2
    assert out["gains"] == pytest.approx(gains) and out["payoff"] == pytest.approx(1.0)
    assert out["pnl"] == pytest.approx(3.0 - 1.0 + gains - 1e-4 * traded)


def test_agrees_with_the_phase8_ledger():
    rng = np.random.default_rng(0)
    S = 100 * np.exp(np.cumsum(np.r_[0.0, 0.01 * rng.standard_normal(15)]))
    K, sigma = 100.0, 0.2
    T = (15 - np.arange(15)) / 365
    h = hg.hedge_holdings(S[:-1], K, T, np.full(15, sigma))
    prem = hg.bs_call(S[0], K, T[0], sigma)
    mine = hg.short_call_pnl(S, K, prem, h)["pnl"]
    days = [dict(time=i, bid=prem, ask=prem, delta=float(h[i]), hedge_price=float(S[i])) for i in range(15)]
    days.append(dict(time=15, bid=0.0, ask=0.01, delta=0.0, hedge_price=float(S[15]), settlement_level=float(S[15])))
    led, log = ob.run_delta_hedged(days, dict(instrument="C", option_type="C", strike=K, multiplier=1.0), -1,
                                   ob.Costs(option_commission=0.0), hedge_unit_multiplier=1.0, hedge_unit_delta=1.0, round_lots=False)
    assert log[-1]["pnl"] == pytest.approx(mine, rel=1e-10, abs=1e-10)


def test_rebalancing_policies():
    S = np.array([100.0, 101, 102, 103, 104, 105])
    T = np.linspace(0.05, 0.01, 6)
    sig = np.full(6, 0.2)
    d = hg.hedge_holdings(S, 100.0, T, sig)
    e = hg.hedge_holdings(S, 100.0, T, sig, "every", every=2)
    assert e[1] == e[0] and e[2] == d[2] and e[3] == d[2]
    b = hg.hedge_holdings(S, 100.0, T, sig, "band", band=1.0)
    assert np.all(b == b[0])                                       # band wider than any delta move: never rebalanced
    with pytest.raises(ValueError):
        hg.hedge_holdings(S, 100.0, T, sig, "weekly")


def test_hedging_at_the_true_volatility_beats_a_wrong_one():
    """Theory check on simulated GBM paths: hedging at the true sigma gives a much smaller P&L
    variance than hedging at a sigma 40% too low or too high (same premium for all rules)."""
    rng = np.random.default_rng(1)
    true, n, T0 = 0.25, 21, 30 / 365
    dt = T0 / n
    res = {s: [] for s in (0.15, 0.25, 0.35)}
    for _ in range(3000):
        S = 100 * np.exp(np.cumsum(np.r_[0.0, true * math.sqrt(dt) * rng.standard_normal(n) - 0.5 * true**2 * dt]))
        Trem = T0 - dt * np.arange(n)
        prem = hg.bs_call(100.0, 100.0, T0, 0.2)
        for s in res:
            res[s].append(hg.short_call_pnl(S, 100.0, prem, hg.hedge_holdings(S[:-1], 100.0, Trem, np.full(n, s)))["pnl"])
    sd = {s: np.std(v) for s, v in res.items()}
    # The true sigma is best, but with 21 daily rebalances the discretisation error is a large part of the
    # variance (sd about 0.53 vs 0.76 and 0.63 here), which caps what any volatility estimate can gain.
    assert sd[0.25] < 0.9 * sd[0.15] and sd[0.25] < 0.9 * sd[0.35]
    # and the mean is the value difference V(0.20) - V(0.25) when hedging at the true volatility
    assert np.mean(res[0.25]) == pytest.approx(hg.bs_call(100, 100, T0, 0.2) - hg.bs_call(100, 100, T0, 0.25), abs=0.03)


# --- Phase 9B ---------------------------------------------------------------------------------------

def test_vega_and_mv_delta():
    p = BlackScholesParams(100.0, 0.0, 0.2, 0.25)
    assert float(hg.bs_call_vega(100.0, 103.0, 0.25, 0.2)) == pytest.approx(analytical.call_vega(p, 103.0), rel=1e-12)
    d, v = float(hg.bs_call_delta(100.0, 103.0, 0.25, 0.2)), float(hg.bs_call_vega(100.0, 103.0, 0.25, 0.2))
    assert float(hg.mv_delta(100.0, 103.0, 0.25, 0.2, -1.0)) == pytest.approx(d - v / 100.0)
    assert float(hg.mv_delta(100.0, 103.0, 0.25, 0.2, 0.0)) == pytest.approx(d)


def test_daily_errors_telescope_to_the_terminal_pnl():
    rng = np.random.default_rng(2)
    S = 100 * np.exp(np.cumsum(np.r_[0.0, 0.01 * rng.standard_normal(10)]))
    sig = 0.2 + 0.02 * rng.standard_normal(11)
    T = (10 - np.arange(11)) / 365
    h = hg.bs_call_delta(S[:-1], 100.0, T[:-1], sig[:-1])
    prem = hg.bs_call(S[0], 100.0, T[0], sig[0])
    e = hg.daily_hedge_errors(S, 100.0, T, sig, h)
    assert e.sum() == pytest.approx(hg.short_call_pnl(S, 100.0, prem, h)["pnl"], rel=1e-10, abs=1e-12)


def test_mv_delta_reduces_hedging_error_variance_under_leverage():
    """Simulated market: implied vol moves with returns, dsigma = beta r + noise (beta = -1),
    option marked at Black-Scholes(sigma_t). The minimum-variance delta must give a smaller
    variance of daily hedging errors than the Black-Scholes delta of the mark."""
    rng = np.random.default_rng(3)
    beta, n, T0 = -1.0, 21, 30 / 365
    eb, em = [], []
    for _ in range(2000):
        r = 0.011 * rng.standard_normal(n)
        S = 100 * np.exp(np.cumsum(np.r_[0.0, r]))
        sig = np.maximum(0.2 + np.cumsum(np.r_[0.0, beta * r + 0.004 * rng.standard_normal(n)]), 0.05)
        T = T0 * (1 - np.arange(n + 1) / n)
        hb = hg.bs_call_delta(S[:-1], 100.0, T[:-1], sig[:-1])
        hm = hg.mv_delta(S[:-1], 100.0, T[:-1], sig[:-1], beta)
        eb.append(hg.daily_hedge_errors(S, 100.0, T, sig, hb))
        em.append(hg.daily_hedge_errors(S, 100.0, T, sig, hm))
    assert np.var(np.concatenate(em)) < 0.8 * np.var(np.concatenate(eb))
