"""Phase 9B: does a minimum-variance delta reduce the variance of delta-hedged option P&L?

    ~/.venvs/mc-greeks/Scripts/python scripts/phase9b_mv_delta_study.py           # trades, tests, figures
    ... --quick: plumbing check on the last 120 days (NOT evidence; computes no statistics)

Protocol: configs/phase9_mv_delta.json (committed in 6553177 before any result was computed).
Same synthetic trades as Phase 9 (Black-Scholes at the VIX on real S&P 500 paths), rebuilt from the
FRED data so no Chronos output is needed. Research only.
Output: results/phase9_mv_delta/<run>/ (trades.csv.gz is not committed).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
CFG = json.loads((ROOT / "configs" / "phase9_mv_delta.json").read_text())
from phase9_hedging_study import BLOCK, CTX, NBOOT, block_boot, holm, windows  # noqa: E402

RULES = ["implied_entry", "implied_current", "mv_current", "mv_entry"]
WIN, MINOBS = 500, 250


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_inputs(quick):
    """Rows from index CTX + 22 on (the Phase 9 sample), with beta_t computed from data up to t only."""
    import phase7_vol_forecast_study as V
    df, sha = V.load()
    dv = df.VIXCLS.diff() / 100
    r = df.r
    beta = (r.rolling(WIN, min_periods=MINOBS).cov(dv) / r.rolling(WIN, min_periods=MINOBS).var()).to_numpy()
    start = CTX + 22
    inp = pd.DataFrame({"idx": np.arange(start, len(df)), "date": df.observation_date.iloc[start:].dt.strftime("%Y-%m-%d").to_numpy(),
                        "S": df.SP500.to_numpy()[start:], "vix": df.VIXCLS.to_numpy()[start:], "beta": beta[start:]})
    if quick:
        inp = inp.iloc[-120:].reset_index(drop=True)
    return inp, sha, str(df.observation_date.iloc[0].date()), str(df.observation_date.iloc[-1].date())


def simulate(inp, costs):
    from mc_greeks import hedging as hg
    dates = pd.to_datetime(inp.date)
    dd = dates.to_numpy().astype("datetime64[D]")
    S, vix, beta = inp.S.to_numpy(), inp.vix.to_numpy() / 100, inp.beta.to_numpy()
    assert np.isfinite(beta).all(), "beta must exist on every trading date used"
    n_win = windows(dates)
    complete = dd + np.timedelta64(30, "D") <= dd[-1]
    entries = [e for e in range(len(inp)) if complete[e] and dates[e] >= pd.Timestamp("2019-01-02")]
    rows, errs = [], []
    for e in entries:
        x = e + n_win[e]
        idx = np.arange(e, x)
        Trem = (dd[x] - dd[idx]).astype(float) / 365.0
        K, path = S[e], S[e:x + 1]
        prem = hg.bs_call(S[e], K, Trem[0], vix[e])
        fixed = np.full(len(idx), vix[e])
        H = {"implied_entry": hg.bs_call_delta(S[idx], K, Trem, fixed),
             "implied_current": hg.bs_call_delta(S[idx], K, Trem, vix[idx]),
             "mv_current": hg.mv_delta(S[idx], K, Trem, vix[idx], beta[idx]),
             "mv_entry": hg.mv_delta(S[idx], K, Trem, fixed, beta[idx])}
        Tpath = np.r_[Trem, 0.0]
        for rule, h in H.items():
            ei = hg.daily_hedge_errors(path, K, Tpath, vix[e:x + 1], h) / S[e] * 1e4
            errs.append(pd.DataFrame({"entry": e, "rule": rule, "day": np.arange(len(idx)), "err": ei}))
            for c in costs:
                o = hg.short_call_pnl(path, K, prem, h, c)
                rows.append(dict(entry=e, date=inp.date.iloc[e], expiry=inp.date.iloc[x], rule=rule, cost_level_bp=c * 1e4,
                                 X=o["pnl"] / S[e] * 1e4, cost_bp=o["cost"] / S[e] * 1e4,
                                 mean_h=float(h.mean()), mean_adj=float((h - H["implied_current" if rule == "mv_current" else "implied_entry"]).mean())
                                 if rule.startswith("mv") else 0.0, err_sum=float(ei.sum()) if c == 0 else np.nan))
    return pd.DataFrame(rows), pd.concat(errs, ignore_index=True)


def var_test(P, a, b, rng):
    xa, xb = P[a].to_numpy(), P[b].to_numpy()
    bs = np.empty(NBOOT)
    for k in range(NBOOT):
        i = block_boot(len(xa), rng)
        bs[k] = xa[i].var(ddof=1) / xb[i].var(ddof=1)
    return float(xa.var(ddof=1) / xb.var(ddof=1)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(np.mean(bs >= 1.0))


def analyse(out, T, E, inp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(CFG["seed"])
    T["date"], T["expiry"] = pd.to_datetime(T.date), pd.to_datetime(T.expiry)
    hold0 = pd.Timestamp("2024-01-01")
    T["period"] = np.where(T.date >= hold0, "holdout", np.where(T.expiry < hold0, "development", "purged"))
    per = T.drop_duplicates("entry").set_index("entry").period
    E["period"] = E.entry.map(per)

    # sanity: daily errors telescope to the zero-cost terminal P&L
    z = T[T.cost_level_bp == 0]
    tele = float(np.max(np.abs(z.err_sum - z.X)))
    assert tele < 1e-6, tele

    def piv(p, c=1.0):
        return T[(T.period == p) & (T.cost_level_bp == c)].pivot_table(index="entry", columns="rule", values="X").sort_index()

    def cvar(x, a=0.05):
        x = np.sort(x)
        return float(x[: max(1, int(a * len(x)))].mean())

    summ = []
    for p in ("development", "holdout"):
        for c in (0.0, 1.0, 5.0):
            P = piv(p, c)
            for rule in RULES:
                x = P[rule].to_numpy()
                sel = T[(T.period == p) & (T.cost_level_bp == c) & (T.rule == rule)]
                summ.append(dict(period=p, cost_bp=c, rule=rule, n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)), cvar5=cvar(x),
                                 mean_cost=float(sel.cost_bp.mean()), mean_delta=float(sel.mean_h.mean()), mean_adjustment=float(sel.mean_adj.mean())))
    Sm = pd.DataFrame(summ)
    Sm.to_csv(out / "summary.csv", index=False)

    v = {"n_trades": {p: int((per == p).sum()) for p in ("development", "holdout", "purged")}, "telescoping_max_abs_bp": tele}
    tests = []
    H = piv("holdout")
    m1 = var_test(H, "mv_current", "implied_current", rng)
    tests.append(dict(test="M1", rule="mv_current", versus="implied_current", var_ratio=m1[0], ci_lo=m1[1], ci_hi=m1[2], p=m1[3], p_holm=m1[3]))
    m23 = [var_test(H, "mv_current", "implied_entry", rng), var_test(H, "mv_entry", "implied_entry", rng)]
    adj = holm(np.array([x[3] for x in m23]))
    for key, rule, x, pa in zip(("M2", "M3"), ("mv_current", "mv_entry"), m23, adj):
        tests.append(dict(test=key, rule=rule, versus="implied_entry", var_ratio=x[0], ci_lo=x[1], ci_hi=x[2], p=x[3], p_holm=float(pa)))
    for p in ("development",):
        D = piv(p)
        for key, a, b in (("dev_M1", "mv_current", "implied_current"), ("dev_M2", "mv_current", "implied_entry"), ("dev_M3", "mv_entry", "implied_entry")):
            x = var_test(D, a, b, rng)
            tests.append(dict(test=key, rule=a, versus=b, var_ratio=x[0], ci_lo=x[1], ci_hi=x[2], p=x[3], p_holm=np.nan))
    for c in (0.0, 5.0):
        Hc = piv("holdout", c)
        for key, a, b in (("M1", "mv_current", "implied_current"), ("M2", "mv_current", "implied_entry"), ("M3", "mv_entry", "implied_entry")):
            x = var_test(Hc, a, b, rng)
            tests.append(dict(test=f"{key}_{c:.0f}bp", rule=a, versus=b, var_ratio=x[0], ci_lo=x[1], ci_hi=x[2], p=x[3], p_holm=np.nan))
    Tt = pd.DataFrame(tests)
    Tt.to_csv(out / "tests.csv", index=False)
    for r in Tt[Tt.test.isin(["M1", "M2", "M3"])].itertuples():
        v[r.test] = {"rule": r.rule, "versus": r.versus, "var_ratio": round(r.var_ratio, 3), "ci": [round(r.ci_lo, 3), round(r.ci_hi, 3)],
                     "p_one_sided": round(r.p, 4), "p_holm": round(r.p_holm, 4), "pass": bool(r.p_holm < 0.05)}

    # M4 (descriptive): Hull-White metric on daily hedging errors, beta path, delta adjustment
    m4 = {}
    for p in ("development", "holdout"):
        Ep = E[E.period == p]
        sse = Ep.groupby("rule").err.apply(lambda e: float(np.mean(e**2)))
        m4[p] = {"daily_error_mean_square_bp2": {k: round(float(sse[k]), 3) for k in RULES},
                 "gain_vs_implied_current": round(1 - float(sse["mv_current"] / sse["implied_current"]), 4),
                 "gain_vs_implied_entry_mv_entry": round(1 - float(sse["mv_entry"] / sse["implied_entry"]), 4)}
    b = inp.assign(date=pd.to_datetime(inp.date)).set_index("date").beta
    m4["beta"] = {"min": round(float(b.min()), 3), "max": round(float(b.max()), 3), "mean_development": round(float(b[: "2023-12-31"].mean()), 3),
                  "mean_holdout": round(float(b["2024-01-01":].mean()), 3)}
    hs = Sm[(Sm.cost_bp == 1.0)].set_index(["period", "rule"])
    m4["mean_delta_adjustment"] = {f"{p}|{k}": round(float(hs.loc[(p, k), "mean_adjustment"]), 4) for p in ("development", "holdout") for k in ("mv_current", "mv_entry")}
    v["M4"] = m4
    for p in ("development", "holdout"):
        v[f"{p}_sd_bp"] = {k: round(float(hs.loc[(p, k), "sd"]), 2) for k in RULES}
        v[f"{p}_mean_bp"] = {k: round(float(hs.loc[(p, k), "mean"]), 2) for k in RULES}
        v[f"{p}_cvar5_bp"] = {k: round(float(hs.loc[(p, k), "cvar5"]), 2) for k in RULES}
        v[f"{p}_mean_cost_bp"] = {k: round(float(hs.loc[(p, k), "mean_cost"]), 3) for k in RULES}
    (out / "verdict.json").write_text(json.dumps(v, indent=2))
    log(json.dumps({k: v[k] for k in ("M1", "M2", "M3")}))

    fd = out / "figures"
    fd.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(b.index, b.to_numpy(), color="#1f1f1e", lw=1)
    axes[0].axvline(pd.Timestamp("2024-01-01"), color="#e34948", ls="--", lw=0.8)
    axes[0].set_title("beta_t: slope of dVIX/100 on the index return (500 days, past only)")
    axes[0].set_ylabel("beta")
    for ax, p in zip(axes[1:], ("holdout",)):
        P = piv(p)
        ax.boxplot([P[k] for k in RULES], showfliers=False)
        ax.set_xticks(range(1, len(RULES) + 1), RULES, fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title("holdout: hedged short ATM call P&L, 1 bp hedge cost")
        ax.set_ylabel("bp of notional (whiskers 1.5 IQR)")
    fig.tight_layout()
    fig.savefig(fd / "fig9b_1_beta_and_pnl.png", bbox_inches="tight"); fig.savefig(fd / "fig9b_1_beta_and_pnl.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results" / "phase9_mv_delta" / ("quick" if a.quick else "study")
    out.mkdir(parents=True, exist_ok=True)
    inp, sha, first, last = load_inputs(a.quick)
    T, E = simulate(inp, (0.0, 1e-4, 5e-4))
    T.to_csv(out / "trades.csv.gz", index=False)
    import subprocess
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"data_sha256": sha, "first_date": first, "last_date": last, "git_commit": git("rev-parse", "HEAD"),
            "config_last_commit": git("log", "-1", "--format=%H", "--", "configs/phase9_mv_delta.json"), "quick": a.quick,
            "block": BLOCK, "nboot": NBOOT}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"{T.entry.nunique()} trades, {len(E)} daily errors")
    if a.quick:
        print("quick run:", len(T), "rows; NaN in X:", bool(T.X.isna().any()), "(no statistics computed)")
        return
    analyse(out, T, E, inp)


if __name__ == "__main__":
    main()
