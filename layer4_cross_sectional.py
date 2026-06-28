"""
Layer 4 - Cross-Sectional Momentum (standalone check)
=====================================================

In the main sweep, momentum was tested on each asset by itself and scored near
zero. But the strongest documented form is *cross-sectional*: ranking assets
against each other. This layer builds that and compares it head-to-head with the
single-asset momentum results from the sweep.

  * Same asset universe and the same minimum-history filter as the main tester.
  * Every 21 trading days (~monthly), rank all assets by trailing return.
  * Lookbacks: 3 months (63d), 6 months (126d), and the standard 12-minus-1
    month version (252d return skipping the most recent 21d, which avoids
    short-term reversal).
  * Long the top third of ranked assets, short the bottom third, equal weight,
    held until the next rebalance.
  * Realistic per-asset transaction costs applied on the turnover.

Validation mirrors the main tester: an in-sample vs out-of-sample split plus a
walk-forward OOS Sharpe and drawdown, so the number is directly comparable to
the single-asset momentum from the sweep. Results are written to a CSV. Nothing
here is tuned to look good - it reports what happens.

    python layer4_cross_sectional.py
    python layer4_cross_sectional.py --quick
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import layer1_data_strategies as L1
import layer2_backtest_funnel as L2

HERE = os.path.dirname(os.path.abspath(__file__))
XSEC_CSV = os.path.join(HERE, "cross_sectional_results.csv")

REBALANCE_EVERY = 21        # trading days (~monthly)

# (label, lookback_days, skip_days). 12-1m skips the most recent month.
LOOKBACKS = [
    ("3m", 63, 0),
    ("6m", 126, 0),
    ("12-1m", 252, 21),
]

# Map each cross-sectional lookback to the closest single-asset ts_momentum
# config in the sweep for a like-for-like comparison.
SINGLE_ASSET_MATCH = {
    "3m": "ts_momentum__lookback63",
    "6m": "ts_momentum__lookback126",
    "12-1m": "ts_momentum__lookback252",
}


# --------------------------------------------------------------------------- #
# Build an aligned close-price panel
# --------------------------------------------------------------------------- #
def build_price_panel(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Align every asset's Close onto a common business-day calendar (forward-fill
    so crypto weekend bars collapse onto the trading week). Columns are tickers.
    """
    closes = {t: df["Close"] for t, df in data.items()}
    panel = pd.DataFrame(closes)
    cal = pd.bdate_range(panel.index.min(), panel.index.max())
    panel = panel.reindex(cal).ffill()
    # Drop the leading region before assets exist; keep rows with >=10 names.
    panel = panel[panel.notna().sum(axis=1) >= min(10, panel.shape[1])]
    return panel


# --------------------------------------------------------------------------- #
# Cross-sectional momentum portfolio
# --------------------------------------------------------------------------- #
def momentum_signal(panel: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Trailing return ending `skip` days ago over `lookback` days."""
    return panel.shift(skip) / panel.shift(skip + lookback) - 1.0


def run_cross_sectional(panel: pd.DataFrame, lookback: int, skip: int,
                        costs: pd.Series, rebalance: int = REBALANCE_EVERY):
    """
    Return the daily net return series of the long-top-third / short-bottom-third
    portfolio, rebalanced every `rebalance` days. Weights are decided on the
    rebalance date from trailing data and applied from the NEXT day (no
    look-ahead).
    """
    signal = momentum_signal(panel, lookback, skip)
    asset_ret = panel.pct_change().fillna(0.0)
    dates = panel.index

    weights = pd.DataFrame(0.0, index=dates, columns=panel.columns)
    rebal_dates = dates[(lookback + skip)::rebalance]

    for dt in rebal_dates:
        row = signal.loc[dt].dropna()
        if len(row) < 6:
            continue
        ranked = row.sort_values()
        third = max(1, len(ranked) // 3)
        shorts = ranked.index[:third]
        longs = ranked.index[-third:]
        w = pd.Series(0.0, index=panel.columns)
        w[longs] = 1.0 / len(longs)
        w[shorts] = -1.0 / len(shorts)
        weights.loc[dt:] = w.values  # hold until overwritten by next rebalance

    # Apply one day later so today's return uses yesterday's decided weights.
    applied = weights.shift(1).fillna(0.0)
    gross = (applied * asset_ret).sum(axis=1)

    # Turnover cost: per-asset cost on the change in weights at each rebalance.
    dw = applied.diff().abs().fillna(applied.abs())
    cost_series = (dw * costs).sum(axis=1)
    net = gross - cost_series

    # restrict to the live region (after first rebalance)
    net = net.loc[rebal_dates[0]:] if len(rebal_dates) else net
    return net


# --------------------------------------------------------------------------- #
# Walk-forward scoring (mirrors Layer 2)
# --------------------------------------------------------------------------- #
def walk_forward_returns(net: pd.Series, n_windows: int = L2.N_WINDOWS,
                         is_frac: float = L2.IS_FRACTION) -> dict:
    n = len(net)
    win = n // n_windows
    is_parts, oos_parts, oos_windows = [], [], []
    for w in range(n_windows):
        start = w * win
        end = n if w == n_windows - 1 else (w + 1) * win
        seg = net.iloc[start:end]
        cut = int(len(seg) * is_frac)
        is_parts.append(seg.iloc[:cut])
        oos_parts.append(seg.iloc[cut:])
        oos_windows.append(L2.sharpe(seg.iloc[cut:]))
    is_ret = pd.concat(is_parts)
    oos_ret = pd.concat(oos_parts)
    return dict(
        is_sharpe=L2.sharpe(is_ret),
        oos_sharpe=L2.sharpe(oos_ret),
        oos_maxdd=L2.max_drawdown(oos_ret),
        full_sharpe=L2.sharpe(net),
        full_maxdd=L2.max_drawdown(net),
        oos_sharpe_by_window=[round(x, 2) for x in oos_windows],
    )


# --------------------------------------------------------------------------- #
# Comparison & report
# --------------------------------------------------------------------------- #
def single_asset_momentum_oos(sweep_df: pd.DataFrame, config_name: str) -> float:
    """Mean OOS Sharpe of the matching single-asset ts_momentum config."""
    sub = sweep_df[sweep_df["name"] == config_name]
    return float(sub["oos_sharpe"].mean()) if len(sub) else float("nan")


def cross_sectional_report(data: dict, sweep_df: pd.DataFrame | None = None,
                           write_csv: bool = True) -> pd.DataFrame:
    panel = build_price_panel(data)
    costs = pd.Series({t: L2.cost_for(t) for t in panel.columns})

    rows = []
    for label, lookback, skip in LOOKBACKS:
        net = run_cross_sectional(panel, lookback, skip, costs)
        wf = walk_forward_returns(net)
        single = (single_asset_momentum_oos(sweep_df, SINGLE_ASSET_MATCH[label])
                  if sweep_df is not None else float("nan"))
        rows.append(dict(
            lookback=label,
            xsec_oos_sharpe=round(wf["oos_sharpe"], 3),
            single_asset_oos_sharpe=round(single, 3),
            xsec_beat_single=bool(wf["oos_sharpe"] > single) if not np.isnan(single) else None,
            xsec_oos_maxdd=round(wf["oos_maxdd"], 3),
            xsec_full_sharpe=round(wf["full_sharpe"], 3),
            xsec_full_maxdd=round(wf["full_maxdd"], 3),
            oos_sharpe_by_window=str(wf["oos_sharpe_by_window"]),
        ))

    out = pd.DataFrame(rows)
    out["synthetic"] = L1.USING_SYNTHETIC
    if write_csv:
        out.to_csv(XSEC_CSV, index=False)

    print("\n" + "=" * 78)
    print("CROSS-SECTIONAL MOMENTUM vs SINGLE-ASSET MOMENTUM (OOS Sharpe)")
    if L1.USING_SYNTHETIC:
        print("  *** SYNTHETIC DATA - numbers are for plumbing only ***")
    print("=" * 78)
    print(f"  {'lookback':9s} {'x-sec OOS':>10s} {'single OOS':>11s} "
          f"{'winner':>14s} {'x-sec OOS DD':>13s}")
    for _, r in out.iterrows():
        if r["xsec_beat_single"] is None:
            winner = "n/a"
        else:
            winner = "cross-sectional" if r["xsec_beat_single"] else "single-asset"
        print(f"  {r['lookback']:9s} {r['xsec_oos_sharpe']:10.2f} "
              f"{r['single_asset_oos_sharpe']:11.2f} {winner:>14s} "
              f"{r['xsec_oos_maxdd']:12.1%}")

    print("\n  Plain statement:")
    for _, r in out.iterrows():
        if r["xsec_beat_single"] is None:
            verdict = "no single-asset baseline available to compare"
        elif r["xsec_beat_single"]:
            verdict = ("ranking assets against each other BEAT trading momentum "
                       "on each one alone")
        else:
            verdict = ("ranking assets did NOT beat single-asset momentum "
                       "(or both are weak)")
        print(f"    {r['lookback']:6s}: {verdict}")

    print("\n  OOS Sharpe by walk-forward window (regime check):")
    for _, r in out.iterrows():
        wins = r["oos_sharpe_by_window"]
        print(f"    {r['lookback']:6s}: {wins}")
    print("    -> if one window carries all the Sharpe, the result leaned on "
          "one regime.")
    print("\n  Drawdowns tend to be deep for L/S momentum; reported as they came "
          "out above.")
    print(f"  Wrote {XSEC_CSV}")
    print("=" * 78)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    quick = "--quick" in sys.argv
    data = L1.download_universe(tickers=L1.UNIVERSE[:12] if quick else None)

    # Need the single-asset momentum baseline from the sweep for comparison.
    sweep_df = None
    if os.path.exists(L2.RESULTS_CSV):
        sweep_df = pd.read_csv(L2.RESULTS_CSV)
    else:
        configs = [c for c in L1.build_configs() if c[0].startswith("ts_momentum")]
        sweep_df = L2.run_sweep(data, configs, write_csv=False)

    cross_sectional_report(data, sweep_df)
