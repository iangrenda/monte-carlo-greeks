"""Phase 9: discrete delta hedging of a short European call along an observed price path.

Profit and loss of selling one call at `premium` and holding h_i index units over
(t_i, t_{i+1}] (a futures-like hedge: gain h_i (S_{i+1} - S_i), no financing):

    PnL = premium - max(S_n - K, 0) + sum_i h_i (S_{i+1} - S_i) - costs,
    costs = c x [ |h_0| S_0 + sum_{i>=1} |h_i - h_{i-1}| S_i + |h_{n-1}| S_n ]

(c = proportional cost per unit of notional traded; the last term unwinds the hedge at expiry).

Why hedging volatility matters: with Black-Scholes Delta at volatility s and r = q = 0, a
second-order expansion of each interval gives

    PnL ~= [V(sigma_premium) - V(s)]_entry + sum_i 1/2 Gamma_i(s) S_i^2 (s^2 dt_i - (dS_i/S_i)^2),

so hedging at the volatility that is actually realised leaves only the (known) entry term plus
discretisation noise, while hedging at a wrong volatility leaves a gamma-weighted sum of
realised-minus-hedge variance whose sign and size depend on the path. A better volatility
estimate can therefore reduce the *variance* of the hedged P&L without changing its mean.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special


def bs_call(S, K, T, sigma):
    """Black-Scholes call with r = q = 0 (forward = spot)."""
    sv = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sv * sv) / sv
    return S * special.ndtr(d1) - K * special.ndtr(d1 - sv)


def bs_call_delta(S, K, T, sigma):
    sv = sigma * np.sqrt(T)
    return special.ndtr((np.log(S / K) + 0.5 * sv * sv) / sv)


def hedge_holdings(S, K, T_rem, sigma, policy: str = "daily", every: int = 1, band: float = 0.0) -> np.ndarray:
    """Holdings h_0..h_{n-1} (index units held over each interval).

    S, T_rem, sigma: arrays over the rebalancing dates 0..n-1 (T_rem > 0).
    policy 'daily': h_i = Delta_i; 'every': update only when i % every == 0;
    'band': update to Delta_i only when |Delta_i - h_{i-1}| > band. The first date always sets the hedge."""
    target = bs_call_delta(np.asarray(S, float), K, np.asarray(T_rem, float), np.asarray(sigma, float))
    if policy == "daily":
        return target
    h = np.empty_like(target)
    h[0] = target[0]
    for i in range(1, len(target)):
        if policy == "every":
            h[i] = target[i] if i % every == 0 else h[i - 1]
        elif policy == "band":
            h[i] = target[i] if abs(target[i] - h[i - 1]) > band else h[i - 1]
        else:
            raise ValueError(f"unknown policy {policy!r}")
    return h


def short_call_pnl(S_path, K, premium, holdings, cost: float = 0.0) -> dict:
    """P&L of a short call hedged with `holdings` (length n) along S_path (length n + 1)."""
    S = np.asarray(S_path, float)
    h = np.asarray(holdings, float)
    gains = float(np.sum(h * np.diff(S)))
    traded = abs(h[0]) * S[0] + float(np.sum(np.abs(np.diff(h)) * S[1:-1])) + abs(h[-1]) * S[-1]
    payoff = max(S[-1] - K, 0.0)
    c = cost * traded
    return {"pnl": premium - payoff + gains - c, "gains": gains, "payoff": payoff, "cost": c, "turnover": traded}
