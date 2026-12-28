"""Phase 9B exploratory diagnosis (post hoc; NOT part of the frozen protocol; changes no verdict).

Why does a large reduction in daily hedging errors not carry over to the terminal P&L?
  1. Serial correlation: Var(sum e_i) versus sum Var(e_i) per trade, pooled.
  2. Direction: regress the P&L difference (mv_current - implied_current) on the window's index return.
Output: results/phase9_mv_delta/study/exploratory/diagnosis.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import phase9b_mv_delta_study as M  # noqa: E402

out = ROOT / "results" / "phase9_mv_delta" / "study"
inp, *_ = M.load_inputs(False)
T, E = M.simulate(inp, (0.0,))
T["period"] = np.where(pd.to_datetime(T.date) >= "2024-01-01", "holdout",
                       np.where(pd.to_datetime(T.expiry) < "2024-01-01", "development", "purged"))
per = T.drop_duplicates("entry").set_index("entry").period
E["period"] = E.entry.map(per)
S = inp.S.to_numpy()
n_win = M.windows(pd.to_datetime(inp.date))
res = {}
for p in ("development", "holdout"):
    d = {}
    for rule in M.RULES:
        Ep = E[(E.period == p) & (E.rule == rule)]
        tot = Ep.groupby("entry").err.sum()
        sumvar = Ep.groupby("entry").err.apply(lambda e: float(np.sum(e**2))).mean()
        d[rule] = {"mean_sum_of_squared_daily_errors_bp2": round(float(sumvar), 1),
                   "mean_squared_terminal_pnl_bp2": round(float(np.mean(tot**2)), 1),
                   "ratio_terminal_to_sum": round(float(np.mean(tot**2) / sumvar), 3)}
    P = T[T.period == p].pivot_table(index="entry", columns="rule", values="X")
    diff = (P.mv_current - P.implied_current).to_numpy()
    ret = np.array([S[e + n_win[e]] / S[e] - 1 for e in P.index]) * 1e4
    b = np.polyfit(ret, diff, 1)
    d["pnl_difference_mv_current_minus_implied_current"] = {
        "mean_bp": round(float(diff.mean()), 2), "slope_on_window_return_bp_per_bp": round(float(b[0]), 4),
        "intercept_bp": round(float(b[1]), 2), "r2": round(float(np.corrcoef(ret, diff)[0, 1] ** 2), 3),
        "mean_window_return_bp": round(float(ret.mean()), 1)}
    res[p] = d
(out / "exploratory").mkdir(exist_ok=True)
(out / "exploratory" / "diagnosis.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
