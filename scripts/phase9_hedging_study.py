"""Phase 9: do volatility forecasts reduce the variance of delta-hedged option P&L?

    HF_HUB_OFFLINE=1 ~/.venvs/chronos/Scripts/python scripts/phase9_hedging_study.py forecast   # daily volatility inputs
    ~/.venvs/mc-greeks/Scripts/python scripts/phase9_hedging_study.py run                         # trades, tests, figures
    ... --quick: plumbing check (NOT evidence; computes no statistics)

Protocol: configs/phase9_hedging.json (committed before any hedging result was computed).
Synthetic option prices (Black-Scholes at the VIX) on real S&P 500 paths. Research only.
Output: results/phase9_hedging/<run>/ (inputs.csv.gz contains index and VIX levels; not committed).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CFG = json.loads((ROOT / "configs" / "phase9_hedging.json").read_text())
CTX = 512
FORECAST_RULES = ["ewma", "garch", "har", "chronos_vix"]
RULES = ["none", "implied_entry", "implied_current", *FORECAST_RULES, "realised_oracle"]
FRONTIER_RULES = ["implied_current", "garch", "chronos_vix"]          # G6 in the frozen protocol
NBOOT, BLOCK = 2000, 21


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def outdir(quick):
    d = ROOT / "results" / "phase9_hedging" / ("quick" if quick else "study")
    d.mkdir(parents=True, exist_ok=True)
    return d


# --- stage 1: daily average-variance forecasts for the next 21 trading days (Chronos environment) ---

def forecast_stage(out, quick):
    import phase7_vol_forecast_study as V
    df, sha = V.load()
    r = df.r.to_numpy()
    n = len(r)
    days = np.arange(CTX + 22, n)
    if quick:
        days = days[-120:]
    ev = V.ewma_var(r)
    avg = lambda k, t: float(np.mean(r[t - k + 1:t + 1] ** 2))
    feats = lambda s: [1.0, math.log(max(r[s] ** 2, 1e-10)), math.log(avg(5, s)), math.log(avg(22, s))]
    fut = np.array([np.mean(r[s + 1:s + 22] ** 2) if s + 21 <= n - 1 else np.nan for s in range(n)])
    v = {k: np.full(len(days), np.nan) for k in FORECAST_RULES}
    theta, coef, s_e = np.array([1e-6, 0.08, 0.9]), None, None
    for i, t in enumerate(days):
        v["ewma"][i] = ev[t]
        if i % 21 == 0:
            theta = V.garch_fit(r[max(0, t - 999):t + 1], theta)
            past = np.arange(22, t - 21 + 1)                                  # targets complete by t
            X = np.array([feats(s) for s in past])
            y = np.log(fut[past])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            s_e = float(np.std(y - X @ coef, ddof=4))
        v["garch"][i] = V.garch_forecast(theta, r[max(0, t - 999):t + 1], 21)
        v["har"][i] = math.exp(coef @ feats(t) + 0.5 * s_e**2)
    log("classical forecasts done")
    t0 = time.perf_counter()
    v["chronos_vix"] = V.mean_square_from_quantiles(V.chronos_quantiles(df, 21, days, True)) / 252
    log(f"chronos_vix: {time.perf_counter() - t0:.0f} s")
    res = pd.DataFrame({"idx": days, "date": df.observation_date.iloc[days].dt.strftime("%Y-%m-%d").to_numpy(),
                        "S": df.SP500.to_numpy()[days], "r": r[days], "vix": df.VIXCLS.to_numpy()[days],
                        **{f"v_{k}": x for k, x in v.items()}})
    res.to_csv(out / "inputs.csv.gz", index=False)
    import chronos
    import torch
    meta = {"data_sha256": sha, "first_date": str(df.observation_date.iloc[0].date()), "last_date": str(df.observation_date.iloc[-1].date()),
            "git_commit": V.git("rev-parse", "HEAD"), "config_last_commit": V.git("log", "-1", "--format=%H", "--", "configs/phase9_hedging.json"),
            "torch": torch.__version__, "chronos": getattr(chronos, "__version__", "?"), "quick": quick}
    (out / "meta_forecast.json").write_text(json.dumps(meta, indent=2))


# --- stage 2: trades (research environment) ------------------------------------------------------

def windows(dates):
    d = dates.to_numpy().astype("datetime64[D]")
    end = np.searchsorted(d, d + np.timedelta64(30, "D"), side="right") - 1
    return end - np.arange(len(d))


def simulate(inp, cost, policies):
    """One row per (entry, rule, policy): X in basis points of entry notional, cost, turnover."""
    from mc_greeks import hedging as hg
    dates = pd.to_datetime(inp.date)
    dd = dates.to_numpy().astype("datetime64[D]")
    S, r, vix = inp.S.to_numpy(), inp.r.to_numpy(), inp.vix.to_numpy() / 100
    n_win = windows(dates)
    complete = dd + np.timedelta64(30, "D") <= dd[-1]
    entries = [e for e in range(len(inp)) if complete[e] and dates[e] >= pd.Timestamp("2019-01-02")]
    rows = []
    for e in entries:
        x = e + n_win[e]
        idx = np.arange(e, x)                                               # rebalancing dates e..x-1
        Trem = (dd[x] - dd[idx]).astype(float) / 365.0
        nrem = x - idx
        K = S[e]
        prem = hg.bs_call(S[e], K, Trem[0], vix[e])
        payoff_path = S[e:x + 1]
        sig = {"implied_entry": np.full(len(idx), vix[e]), "implied_current": vix[idx]}
        for k in FORECAST_RULES:
            sig[k] = np.sqrt(inp[f"v_{k}"].to_numpy()[idx] * nrem / Trem)
        csum = np.concatenate([[0.0], np.cumsum(r[e + 1:x + 1] ** 2)])      # squared returns over (e, x]
        sig["realised_oracle"] = np.sqrt(np.maximum((csum[-1] - csum[idx - e]) / Trem, 1e-8))
        out_none = hg.short_call_pnl(payoff_path, K, prem, np.zeros(len(idx)), cost)
        rows.append(dict(entry=e, date=inp.date.iloc[e], rule="none", policy="daily", X=out_none["pnl"] / S[e] * 1e4, cost_bp=0.0, turnover=0.0))
        for rule, s in sig.items():
            for pol in policies:
                if pol != "daily" and rule not in FRONTIER_RULES:
                    continue
                kind, arg = pol.split(":") if ":" in pol else (pol, None)
                h = hg.hedge_holdings(S[idx], K, Trem, s, "every" if kind == "every" else kind,
                                      every=int(arg) if kind == "every" else 1, band=float(arg) if kind == "band" else 0.0)
                o = hg.short_call_pnl(payoff_path, K, prem, h, cost)
                rows.append(dict(entry=e, date=inp.date.iloc[e], rule=rule, policy=pol, X=o["pnl"] / S[e] * 1e4,
                                 cost_bp=o["cost"] / S[e] * 1e4, turnover=o["turnover"] / S[e]))
    T = pd.DataFrame(rows)
    T["expiry"] = [inp.date.iloc[e + n_win[e]] for e in T.entry]
    return T


def block_boot(n, rng):
    k = int(math.ceil(n / BLOCK))
    st = rng.integers(0, n - BLOCK + 1, size=k)
    return (st[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n]


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def run_stage(out, quick):
    inp = pd.read_csv(out / "inputs.csv.gz")
    policies = ["daily", "every:2", "every:5", "band:0.02", "band:0.05", "band:0.1", "band:0.2"]
    frames = []
    for c in (0.0, 1e-4, 5e-4):
        T = simulate(inp, c, policies)
        T["cost_level_bp"] = c * 1e4
        frames.append(T)
        log(f"cost {c * 1e4:.0f} bp: {T.entry.nunique()} trades")
    T = pd.concat(frames, ignore_index=True)
    T.to_csv(out / "trades.csv.gz", index=False)
    if quick:
        print("quick run:", len(T), "rows; NaN in X:", bool(T.X.isna().any()), "(no statistics computed)")
        return
    analyse(out, T)


def analyse(out, T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(CFG["seed"])
    T["date"], T["expiry"] = pd.to_datetime(T.date), pd.to_datetime(T.expiry)
    hold0 = pd.Timestamp("2024-01-01")
    T["period"] = np.where(T.date >= hold0, "holdout", np.where(T.expiry < hold0, "development", "purged"))
    v = {"n_trades": {p: int(T[(T.period == p) & (T.rule == "none") & (T.cost_level_bp == 1)].shape[0]) for p in ("development", "holdout", "purged")}}
    main = T[(T.policy == "daily")]

    def piv(period, cost=1.0):
        d = main[(main.period == period) & (main.cost_level_bp == cost)]
        return d.pivot_table(index="entry", columns="rule", values="X").sort_index()

    def cvar(x, a=0.05):
        x = np.sort(x)
        return float(x[: max(1, int(a * len(x)))].mean())

    summ = []
    for p in ("development", "holdout"):
        for cost in (0.0, 1.0, 5.0):
            P = piv(p, cost)
            for rule in RULES:
                x = P[rule].to_numpy()
                summ.append(dict(period=p, cost_bp=cost, rule=rule, n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)),
                                 rms=float(np.sqrt(np.mean(x**2))), cvar5=cvar(x),
                                 mean_cost=float(main[(main.period == p) & (main.cost_level_bp == cost) & (main.rule == rule)].cost_bp.mean())))
    Sm = pd.DataFrame(summ)
    Sm.to_csv(out / "summary.csv", index=False)

    def var_test(P, a, b, two_sided=False):
        xa, xb = P[a].to_numpy(), P[b].to_numpy()
        ratio = xa.var(ddof=1) / xb.var(ddof=1)
        bs = []
        for _ in range(NBOOT):
            i = block_boot(len(xa), rng)
            bs.append(xa[i].var(ddof=1) / xb[i].var(ddof=1))
        bs = np.array(bs)
        p1 = float(np.mean(bs >= 1.0))
        p = 2 * min(p1, 1 - p1) if two_sided else p1
        return float(ratio), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), min(p, 1.0)

    H = piv("holdout")
    tests = []
    for den, key in (("implied_entry", "G2"), ("implied_current", "G3")):
        res = [var_test(H, k, den) for k in FORECAST_RULES]
        adj = holm(np.array([x[3] for x in res]))
        for k, x, pa in zip(FORECAST_RULES, res, adj):
            tests.append(dict(test=key, rule=k, versus=den, var_ratio=x[0], ci_lo=x[1], ci_hi=x[2], p=x[3], p_holm=float(pa)))
    g4 = var_test(H, "chronos_vix", "garch", two_sided=True)
    tests.append(dict(test="G4", rule="chronos_vix", versus="garch", var_ratio=g4[0], ci_lo=g4[1], ci_hi=g4[2], p=g4[3], p_holm=g4[3]))
    for p in ("development",):
        D = piv(p)
        for den in ("implied_entry", "implied_current"):
            for k in FORECAST_RULES:
                x = var_test(D, k, den)
                tests.append(dict(test=f"dev_vs_{den}", rule=k, versus=den, var_ratio=x[0], ci_lo=x[1], ci_hi=x[2], p=x[3], p_holm=np.nan))
    Tt = pd.DataFrame(tests)
    Tt.to_csv(out / "tests.csv", index=False)

    hs = Sm[(Sm.period == "holdout") & (Sm.cost_bp == 1.0)].set_index("rule")
    v["G1_sd_ratio_vs_none"] = {k: round(float(hs.loc[k, "sd"] / hs.loc["none", "sd"]), 3) for k in RULES if k != "none"}
    v["G1_pass"] = bool(all(x <= 0.5 for k, x in v["G1_sd_ratio_vs_none"].items()))
    for key in ("G2", "G3"):
        x = Tt[Tt.test == key]
        v[key] = {r.rule: {"var_ratio": round(r.var_ratio, 3), "ci": [round(r.ci_lo, 3), round(r.ci_hi, 3)], "p_holm": round(r.p_holm, 4)} for r in x.itertuples()}
        v[f"{key}_pass"] = bool((x.p_holm < 0.05).any())
    v["G4"] = {"var_ratio": round(g4[0], 3), "ci": [round(g4[1], 3), round(g4[2], 3)], "p_two_sided": round(g4[3], 4)}
    gap = hs.loc["implied_entry", "sd"] ** 2 - hs.loc["realised_oracle", "sd"] ** 2
    v["G5_share_of_gap_closed"] = {k: round(float((hs.loc["implied_entry", "sd"] ** 2 - hs.loc[k, "sd"] ** 2) / gap), 3)
                                   for k in ["implied_current", *FORECAST_RULES, "realised_oracle"]}
    v["holdout_sd_bp"] = {k: round(float(hs.loc[k, "sd"]), 2) for k in RULES}
    v["holdout_mean_bp"] = {k: round(float(hs.loc[k, "mean"]), 2) for k in RULES}
    v["holdout_cvar5_bp"] = {k: round(float(hs.loc[k, "cvar5"]), 2) for k in RULES}
    ds = Sm[(Sm.period == "development") & (Sm.cost_bp == 1.0)].set_index("rule")
    v["development_sd_bp"] = {k: round(float(ds.loc[k, "sd"]), 2) for k in RULES}
    v["development_var_ratio_vs_implied_entry"] = {r.rule: round(r.var_ratio, 3) for r in Tt[Tt.test == "dev_vs_implied_entry"].itertuples()}
    # G6 frontier
    fr = T[T.rule.isin(["implied_current", "garch", "chronos_vix"]) & (T.period == "holdout")].groupby(["cost_level_bp", "rule", "policy"]).agg(
        sd=("X", lambda x: float(np.std(x, ddof=1))), mean_cost=("cost_bp", "mean"), mean=("X", "mean")).reset_index()
    fr.to_csv(out / "frontier_holdout.csv", index=False)
    v["G6_holdout_1bp"] = {f"{r.rule}|{r.policy}": [round(r.sd, 2), round(r.mean_cost, 3)] for r in fr[fr.cost_level_bp == 1].itertuples()}
    (out / "verdict.json").write_text(json.dumps(v, indent=2))
    log(json.dumps({k: v[k] for k in v if k.endswith("pass")}))

    fd = out / "figures"
    fd.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    order = ["implied_entry", "implied_current", *FORECAST_RULES, "realised_oracle"]
    for ax, p in zip(axes, ("development", "holdout")):
        P = piv(p)
        ax.boxplot([P[k] for k in order], showfliers=False)
        ax.set_xticks(range(1, len(order) + 1), order, rotation=30, ha="right", fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{p}: delta-hedged short ATM call, 1 bp hedge cost")
        ax.set_ylabel("P&L, basis points of notional (whiskers 1.5 IQR)")
    fig.tight_layout()
    fig.savefig(fd / "fig9_1_pnl_by_rule.png", bbox_inches="tight"); fig.savefig(fd / "fig9_1_pnl_by_rule.pdf", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    col = {"implied_current": "#1f1f1e", "garch": "#e34948", "chronos_vix": "#2a78d6"}
    for rule, c in col.items():
        d = fr[(fr.rule == rule) & (fr.cost_level_bp == 1)]
        ax.plot(d.mean_cost, d.sd, "o", color=c, label=rule)
        for rr in d.itertuples():
            ax.annotate(rr.policy, (rr.mean_cost, rr.sd), fontsize=6, color=c)
    ax.set_xlabel("mean hedging cost (bp of notional), 1 bp per unit traded")
    ax.set_ylabel("sd of hedged P&L (bp)")
    ax.set_title("Holdout: hedge accuracy against hedging cost")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fd / "fig9_2_frontier.png", bbox_inches="tight"); fig.savefig(fd / "fig9_2_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


# --- exploratory (post hoc; NOT part of the frozen protocol) -----------------------------------------

def explore_stage(out):
    """Diagnose the mechanism behind the frozen results. Variants (daily rebalancing, 1 bp):
    sigma fixed at entry from each forecast (level only, no daily re-estimation), and the realised
    volatility of the whole window held fixed (a cleaner perfect-volatility benchmark than the
    pre-registered remaining-window oracle). Results go to exploratory/ and change no verdict."""
    from mc_greeks import hedging as hg
    inp = pd.read_csv(out / "inputs.csv.gz")
    dates = pd.to_datetime(inp.date)
    dd = dates.to_numpy().astype("datetime64[D]")
    S, r, vix = inp.S.to_numpy(), inp.r.to_numpy(), inp.vix.to_numpy() / 100
    n_win = windows(dates)
    complete = dd + np.timedelta64(30, "D") <= dd[-1]
    rows = []
    for e in [e for e in range(len(inp)) if complete[e] and dates[e] >= pd.Timestamp("2019-01-02")]:
        x = e + n_win[e]
        idx = np.arange(e, x)
        Trem = (dd[x] - dd[idx]).astype(float) / 365.0
        K = S[e]
        prem = hg.bs_call(S[e], K, Trem[0], vix[e])
        sig = {"implied_entry": vix[e], "oracle_full_window": math.sqrt(np.sum(r[e + 1:x + 1] ** 2) / Trem[0])}
        for k in FORECAST_RULES:
            sig[f"{k}_fixed_at_entry"] = math.sqrt(inp[f"v_{k}"].iloc[e] * n_win[e] / Trem[0])
        for name, s in sig.items():
            o = hg.short_call_pnl(S[e:x + 1], K, prem, hg.hedge_holdings(S[idx], K, Trem, np.full(len(idx), s)), 1e-4)
            rows.append(dict(entry=e, date=inp.date.iloc[e], expiry=inp.date.iloc[x], rule=name, X=o["pnl"] / S[e] * 1e4))
    E = pd.DataFrame(rows)
    E["date"], E["expiry"] = pd.to_datetime(E.date), pd.to_datetime(E.expiry)
    hold0 = pd.Timestamp("2024-01-01")
    E["period"] = np.where(E.date >= hold0, "holdout", np.where(E.expiry < hold0, "development", "purged"))
    rng = np.random.default_rng(CFG["seed"] + 1)
    res = {}
    for p in ("development", "holdout"):
        P = E[E.period == p].pivot_table(index="entry", columns="rule", values="X").sort_index()
        base = P["implied_entry"].to_numpy()
        res[p] = {}
        for k in P.columns:
            xa = P[k].to_numpy()
            bs = []
            for _ in range(NBOOT):
                i = block_boot(len(xa), rng)
                bs.append(xa[i].var(ddof=1) / base[i].var(ddof=1))
            res[p][k] = {"sd_bp": round(float(xa.std(ddof=1)), 2), "var_ratio_vs_implied_entry": round(float(xa.var(ddof=1) / base.var(ddof=1)), 3),
                         "ci": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], "mean_bp": round(float(xa.mean()), 2)}
    d = out / "exploratory"
    d.mkdir(exist_ok=True)
    (d / "fixed_sigma_variants.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["forecast", "run", "explore"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = outdir(a.quick)
    if a.stage == "forecast":
        forecast_stage(out, a.quick)
    elif a.stage == "run":
        run_stage(out, a.quick)
    else:
        explore_stage(out)
