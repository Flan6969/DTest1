"""
Layer 3 - Robustness Checks
===========================

Builds on the funnel. Two checks that catch survivors that only worked by luck
or one magic setting.

  1. PARAMETER SENSITIVITY - for each family, group all its parameter configs and
     report mean OOS Sharpe, the std of OOS Sharpe across configs, and the
     fraction of configs with positive OOS Sharpe. A family that only works on
     one exact setting and falls apart on the rest is a curve-fit red flag; a
     tight spread with a high positive fraction means the edge is broad.

  2. BOOTSTRAP STRESS TEST - for each top survivor, resample its OOS daily
     returns a few hundred times (default 200) to get a distribution of outcomes
     instead of the single path that happened. Report 5th / 50th / 95th
     percentile Sharpe and the worst-case drawdown, and flag each survivor
     solid or fragile by its worst-case drawdown.

Both write CSVs so they can be charted later.

    python layer3_robustness.py            # full
    python layer3_robustness.py --quick    # smoke test
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import layer1_data_strategies as L1
import layer2_backtest_funnel as L2

HERE = os.path.dirname(os.path.abspath(__file__))
SENSITIVITY_CSV = os.path.join(HERE, "param_sensitivity.csv")
BOOTSTRAP_CSV = os.path.join(HERE, "bootstrap_results.csv")

N_BOOTSTRAP = 200
FRAGILE_DD_THRESHOLD = -0.50   # worst-case bootstrap DD worse than this => fragile
MAX_SURVIVORS_TESTED = 30      # bootstrap the strongest survivors


# --------------------------------------------------------------------------- #
# 1. Parameter sensitivity
# --------------------------------------------------------------------------- #
def parameter_sensitivity(df: pd.DataFrame, write_csv: bool = True) -> pd.DataFrame:
    """
    Collapse each (config) to its mean OOS Sharpe across assets, then per family
    report the mean / std / positive-fraction across its configs.
    """
    per_config = (
        df.groupby(["family", "name"])["oos_sharpe"].mean().reset_index()
    )
    rows = []
    for family, grp in per_config.groupby("family"):
        s = grp["oos_sharpe"]
        rows.append(dict(
            family=family,
            n_configs=len(s),
            mean_oos_sharpe=round(s.mean(), 4),
            std_oos_sharpe=round(s.std(ddof=0), 4),
            frac_positive=round((s > 0).mean(), 4),
            min_oos_sharpe=round(s.min(), 4),
            max_oos_sharpe=round(s.max(), 4),
        ))
    out = pd.DataFrame(rows).sort_values("mean_oos_sharpe", ascending=False)
    out["synthetic"] = L1.USING_SYNTHETIC

    if write_csv:
        out.to_csv(SENSITIVITY_CSV, index=False)

    print("\n" + "=" * 72)
    print("PARAMETER SENSITIVITY (per family, across its parameter configs)")
    if L1.USING_SYNTHETIC:
        print("  *** SYNTHETIC DATA - numbers are for plumbing only ***")
    print("=" * 72)
    print(f"  {'family':20s} {'#cfg':>5s} {'mean':>7s} {'std':>7s} "
          f"{'frac+':>6s} {'verdict':>16s}")
    for _, r in out.iterrows():
        verdict = _sensitivity_verdict(r["mean_oos_sharpe"],
                                       r["std_oos_sharpe"],
                                       r["frac_positive"])
        print(f"  {r['family'][:20]:20s} {int(r['n_configs']):5d} "
              f"{r['mean_oos_sharpe']:7.2f} {r['std_oos_sharpe']:7.2f} "
              f"{r['frac_positive']:6.0%} {verdict:>16s}")
    print(f"\n  Wrote {SENSITIVITY_CSV}")
    print("=" * 72)
    return out


def _sensitivity_verdict(mean: float, std: float, frac_pos: float) -> str:
    """Broad edge = positive mean, tight spread, most configs positive."""
    if mean > 0.2 and frac_pos >= 0.7 and std < max(abs(mean), 0.3):
        return "broad edge"
    if frac_pos <= 0.4 or (mean <= 0 and std > 0.4):
        return "curve-fit risk"
    return "mixed"


# --------------------------------------------------------------------------- #
# 2. Bootstrap stress test
# --------------------------------------------------------------------------- #
def _oos_returns_for(name: str, ticker: str, data: dict,
                     config_lookup: dict) -> pd.Series:
    """Recompute the stitched OOS return series for one survivor."""
    func, params = config_lookup[name]
    df = data[ticker]
    m = L2.run_backtest(df, func, params, L2.cost_for(ticker))
    return m["oos_returns"]


def bootstrap_stress_test(df: pd.DataFrame, data: dict,
                          n_boot: int = N_BOOTSTRAP,
                          write_csv: bool = True,
                          seed: int = 42) -> pd.DataFrame:
    """
    Resample (with replacement) each top survivor's OOS daily returns `n_boot`
    times. Each draw is a different path => a distribution of Sharpe and
    drawdown rather than the one history that happened. Sampling with
    replacement (not a pure permutation) is what makes Sharpe vary; a pure
    reshuffle leaves Sharpe unchanged because mean/std are order-invariant.
    """
    configs = L1.build_configs()
    config_lookup = {name: (func, params) for name, func, params, _ in configs}

    survivors = (df[df["survived"]]
                 .sort_values("oos_sharpe", ascending=False)
                 .head(MAX_SURVIVORS_TESTED))

    rng = np.random.default_rng(seed)
    rows = []
    for _, s in survivors.iterrows():
        r = _oos_returns_for(s["name"], s["ticker"], data, config_lookup).dropna()
        if len(r) < 30:
            continue
        vals = r.values
        sharpes = np.empty(n_boot)
        dds = np.empty(n_boot)
        for i in range(n_boot):
            sample = rng.choice(vals, size=len(vals), replace=True)
            sd = sample.std()
            sharpes[i] = 0.0 if sd == 0 else sample.mean() / sd * np.sqrt(252)
            eq = np.cumprod(1 + sample)
            dds[i] = (eq / np.maximum.accumulate(eq) - 1).min()

        worst_dd = float(dds.min())
        rows.append(dict(
            name=s["name"], ticker=s["ticker"], family=L1.family_of(s["name"]),
            actual_oos_sharpe=round(float(s["oos_sharpe"]), 4),
            actual_oos_maxdd=round(float(s["oos_maxdd"]), 4),
            boot_sharpe_p5=round(float(np.percentile(sharpes, 5)), 4),
            boot_sharpe_p50=round(float(np.percentile(sharpes, 50)), 4),
            boot_sharpe_p95=round(float(np.percentile(sharpes, 95)), 4),
            boot_worst_dd=round(worst_dd, 4),
            boot_median_dd=round(float(np.percentile(dds, 50)), 4),
            flag="solid" if worst_dd > FRAGILE_DD_THRESHOLD else "fragile",
        ))

    out = pd.DataFrame(rows)
    out["synthetic"] = L1.USING_SYNTHETIC
    if write_csv:
        out.to_csv(BOOTSTRAP_CSV, index=False)

    print("\n" + "=" * 90)
    print(f"BOOTSTRAP STRESS TEST ({n_boot} resamples per survivor, "
          f"fragile if worst-case DD < {FRAGILE_DD_THRESHOLD:.0%})")
    if L1.USING_SYNTHETIC:
        print("  *** SYNTHETIC DATA - numbers are for plumbing only ***")
    print("=" * 90)
    if len(out) == 0:
        print("  (no survivors to stress test)")
    else:
        print(f"  {'name':34s} {'tick':6s} {'Shrp5':>6s} {'Shrp50':>7s} "
              f"{'Shrp95':>7s} {'worstDD':>8s} {'flag':>8s}")
        for _, r in out.iterrows():
            print(f"  {r['name'][:34]:34s} {r['ticker']:6s} "
                  f"{r['boot_sharpe_p5']:6.2f} {r['boot_sharpe_p50']:7.2f} "
                  f"{r['boot_sharpe_p95']:7.2f} {r['boot_worst_dd']:8.1%} "
                  f"{r['flag']:>8s}")
        n_solid = int((out["flag"] == "solid").sum())
        print(f"\n  {n_solid}/{len(out)} survivors flagged SOLID, "
              f"{len(out) - n_solid} FRAGILE")
    print(f"  Wrote {BOOTSTRAP_CSV}")
    print("=" * 90)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    quick = "--quick" in sys.argv
    data = L1.download_universe(tickers=L1.UNIVERSE[:6] if quick else None)
    configs = L1.build_configs()
    if quick:
        configs = configs[::4]
    df = L2.run_sweep(data, configs, write_csv=True)
    L2.funnel_report(df)
    parameter_sensitivity(df)
    bootstrap_stress_test(df, data, n_boot=50 if quick else N_BOOTSTRAP)
