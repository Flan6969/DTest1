"""
Layer 2 - Backtest Engine, Walk-Forward Validation & Survival Funnel
====================================================================

Builds on Layer 1. Provides:
  * BACKTEST   - position * next-day return minus per-side transaction cost;
                 annualized Sharpe, max drawdown, trade count.
  * WALK-FORWARD - split each asset into 5 sequential windows, 70% in-sample /
                 30% out-of-sample per window, stitch the 5 OOS tails into one
                 combined series and score Sharpe / max drawdown on THAT. That
                 stitched out-of-sample number is the one that matters, because
                 the strategy was never tuned on it.
  * SWEEP      - run every (config x asset) combo, write sweep_results.csv.
  * SIX FILTERS - the survival funnel (all thresholds configurable).
  * FUNNEL REPORT - attrition, survival by category/family, top survivors.

Run directly:

    python layer2_backtest_funnel.py            # full sweep
    python layer2_backtest_funnel.py --quick    # small universe smoke test
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

import layer1_data_strategies as L1

RESULTS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_results.csv")

# --------------------------------------------------------------------------- #
# Cost model & filter thresholds (all configurable)
# --------------------------------------------------------------------------- #
DEFAULT_COST = 0.0001       # 1 bp per side
CRYPTO_COST = 0.0010        # 10 bp per side for crypto (wider spreads)

FILTERS = dict(
    max_dd_floor=-0.35,     # 1. OOS max drawdown must be better than this
    min_oos_sharpe=0.5,     # 2. OOS Sharpe above this
    max_oos_sharpe=2.5,     # 3. OOS Sharpe below this (above = asset did the work)
    overfit_factor=1.30,    # 4. OOS Sharpe <= factor * IS Sharpe (gap = overfit)
    min_trades=30,          # 5. at least this many OOS trades
    # 6. IS Sharpe must be positive
)

N_WINDOWS = 5
IS_FRACTION = 0.70


def cost_for(ticker: str) -> float:
    return CRYPTO_COST if ticker in L1.CRYPTO_ASSETS else DEFAULT_COST


# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #
def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) < 2:
        return 0.0
    sd = r.std()
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float(r.mean() / sd * np.sqrt(252))


def max_drawdown(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) == 0:
        return 0.0
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def trade_count(position: pd.Series) -> int:
    """Number of times the position changes."""
    return int((position.diff().abs() > 1e-9).sum())


def strategy_returns(df: pd.DataFrame, position: pd.Series, cost: float):
    """
    Daily net return = position * asset return, minus per-side cost on turnover.

    `position` is already shifted one bar in Layer 1, so position[t] (decided
    from data through t-1) times today's return ret[t] is exactly "position
    times the next-day return" with no look-ahead.
    """
    ret = df["Close"].pct_change().fillna(0.0)
    pos = position.reindex(df.index).fillna(0.0)
    gross = pos * ret
    turnover = pos.diff().abs().fillna(pos.abs())
    net = gross - turnover * cost
    return net, pos


# --------------------------------------------------------------------------- #
# Walk-forward validation
# --------------------------------------------------------------------------- #
def walk_forward(net: pd.Series, position: pd.Series,
                 n_windows: int = N_WINDOWS, is_frac: float = IS_FRACTION) -> dict:
    """
    Split the series into `n_windows` sequential blocks. In each block the first
    `is_frac` is in-sample and the remainder out-of-sample. Stitch the OOS tails
    into one combined series and score it. Returns IS/OOS Sharpe, OOS max
    drawdown, OOS trade count, and the stitched OOS return series (for Layer 3).
    """
    n = len(net)
    if n < n_windows * 10:
        return dict(is_sharpe=0.0, oos_sharpe=0.0, oos_maxdd=0.0,
                    oos_trades=0, oos_returns=pd.Series(dtype=float))

    win = n // n_windows
    is_parts, oos_parts, oos_pos_parts = [], [], []
    for w in range(n_windows):
        start = w * win
        end = n if w == n_windows - 1 else (w + 1) * win
        seg_net = net.iloc[start:end]
        seg_pos = position.iloc[start:end]
        cut = int(len(seg_net) * is_frac)
        is_parts.append(seg_net.iloc[:cut])
        oos_parts.append(seg_net.iloc[cut:])
        oos_pos_parts.append(seg_pos.iloc[cut:])

    is_ret = pd.concat(is_parts)
    oos_ret = pd.concat(oos_parts)
    oos_pos = pd.concat(oos_pos_parts)

    return dict(
        is_sharpe=sharpe(is_ret),
        oos_sharpe=sharpe(oos_ret),
        oos_maxdd=max_drawdown(oos_ret),
        oos_trades=trade_count(oos_pos),
        oos_returns=oos_ret,
    )


def run_backtest(df: pd.DataFrame, func, params: dict, cost: float) -> dict:
    """Compute positions for one config on one asset and walk-forward score it."""
    position = func(df, **params)
    net, pos = strategy_returns(df, position, cost)
    return walk_forward(net, pos)


# --------------------------------------------------------------------------- #
# Six-filter survival funnel
# --------------------------------------------------------------------------- #
def evaluate_filters(row: dict, f: dict = FILTERS) -> dict:
    """Return a dict of the six pass/fail booleans plus an overall `survived`."""
    checks = {
        "f1_drawdown": row["oos_maxdd"] > f["max_dd_floor"],
        "f2_sharpe_min": row["oos_sharpe"] > f["min_oos_sharpe"],
        "f3_sharpe_max": row["oos_sharpe"] < f["max_oos_sharpe"],
        "f4_overfit": row["oos_sharpe"] <= f["overfit_factor"] * row["is_sharpe"],
        "f5_trades": row["oos_trades"] >= f["min_trades"],
        "f6_is_positive": row["is_sharpe"] > 0,
    }
    checks["survived"] = all(checks.values())
    return checks


# --------------------------------------------------------------------------- #
# The sweep
# --------------------------------------------------------------------------- #
def run_sweep(data: dict[str, pd.DataFrame] | None = None,
              configs: list | None = None,
              write_csv: bool = True) -> pd.DataFrame:
    if data is None:
        data = L1.download_universe()
    if configs is None:
        configs = L1.build_configs()

    total = len(configs) * len(data)
    print(f"\nRunning sweep: {len(configs)} configs x {len(data)} assets "
          f"= {total} backtests...")

    rows = []
    done = 0
    t0 = time.time()
    for name, func, params, category in configs:
        family = L1.family_of(name)
        for ticker, df in data.items():
            try:
                m = run_backtest(df, func, params, cost_for(ticker))
            except Exception as exc:
                print(f"  ! {name} on {ticker} failed: {exc}")
                continue
            row = dict(
                name=name, family=family, category=category, ticker=ticker,
                is_sharpe=round(m["is_sharpe"], 4),
                oos_sharpe=round(m["oos_sharpe"], 4),
                oos_maxdd=round(m["oos_maxdd"], 4),
                oos_trades=m["oos_trades"],
            )
            row.update(evaluate_filters(row))
            rows.append(row)
            done += 1
        if done and done % 500 < len(data):
            elapsed = time.time() - t0
            print(f"  ... {done}/{total} backtests ({elapsed:.0f}s)")

    df = pd.DataFrame(rows)
    df["synthetic"] = L1.USING_SYNTHETIC
    if write_csv:
        df.to_csv(RESULTS_CSV, index=False)
        print(f"Wrote {len(df)} rows to {RESULTS_CSV}")
    print(f"Total backtests completed: {len(df)} ({time.time() - t0:.0f}s)")
    return df


# --------------------------------------------------------------------------- #
# Funnel report
# --------------------------------------------------------------------------- #
def funnel_report(df: pd.DataFrame) -> None:
    total = len(df)
    positive = int((df["oos_sharpe"] > 0).sum())
    cleared = int((df["oos_sharpe"] > FILTERS["min_oos_sharpe"]).sum())
    survived = int(df["survived"].sum())

    print("\n" + "=" * 64)
    print("SURVIVAL FUNNEL")
    if L1.USING_SYNTHETIC:
        print("  *** SYNTHETIC DATA - numbers are for plumbing only ***")
    print("=" * 64)
    print(f"  Total backtests          : {total}")
    print(f"  Positive OOS Sharpe      : {positive:6d}  "
          f"({_pct(positive, total)})")
    print(f"  Cleared OOS Sharpe > {FILTERS['min_oos_sharpe']:<4} : {cleared:6d}  "
          f"({_pct(cleared, total)})")
    print(f"  Survived all six filters : {survived:6d}  "
          f"({_pct(survived, total)})")

    # Per-filter attrition (how many pass each individual gate).
    print("\n  Per-filter pass counts (of all backtests):")
    for key, label in [
        ("f1_drawdown", "1. OOS max DD better than -35%"),
        ("f2_sharpe_min", "2. OOS Sharpe > 0.5"),
        ("f3_sharpe_max", "3. OOS Sharpe < 2.5"),
        ("f4_overfit", "4. OOS <= 1.3x IS (overfit gap)"),
        ("f5_trades", "5. >= 30 trades"),
        ("f6_is_positive", "6. IS Sharpe positive"),
    ]:
        c = int(df[key].sum())
        print(f"    {label:34s}: {c:6d}  ({_pct(c, total)})")

    # Survival by category.
    print("\n  Survival rate by CATEGORY:")
    _group_table(df, "category")

    # Survival by family.
    print("\n  Survival rate by FAMILY (top 15 by survival rate):")
    _group_table(df, "family", top=15, sort_by_rate=True)

    # Top survivors.
    surv = df[df["survived"]].sort_values("oos_sharpe", ascending=False)
    print(f"\n  TOP SURVIVORS ({len(surv)} total):")
    if len(surv) == 0:
        print("    (none survived all six filters)")
    else:
        print(f"    {'name':40s} {'ticker':8s} {'OOS Shrp':>9s} "
              f"{'IS Shrp':>8s} {'OOS DD':>8s} {'trades':>7s}")
        for _, r in surv.head(25).iterrows():
            print(f"    {r['name'][:40]:40s} {r['ticker']:8s} "
                  f"{r['oos_sharpe']:9.2f} {r['is_sharpe']:8.2f} "
                  f"{r['oos_maxdd']:8.1%} {r['oos_trades']:7d}")
    print("=" * 64)


def _pct(a: int, b: int) -> str:
    return f"{(100 * a / b if b else 0):.1f}%"


def _group_table(df: pd.DataFrame, key: str, top: int | None = None,
                 sort_by_rate: bool = False) -> None:
    g = df.groupby(key).agg(
        n=("survived", "size"),
        survivors=("survived", "sum"),
        mean_oos_sharpe=("oos_sharpe", "mean"),
    )
    g["survival_rate"] = g["survivors"] / g["n"]
    g = g.sort_values("survival_rate" if sort_by_rate else "mean_oos_sharpe",
                      ascending=False)
    if top:
        g = g.head(top)
    print(f"    {key:18s} {'n':>6s} {'surv':>6s} {'rate':>7s} {'mean_OOS_Shrp':>14s}")
    for idx, r in g.iterrows():
        print(f"    {str(idx)[:18]:18s} {int(r['n']):6d} {int(r['survivors']):6d} "
              f"{r['survival_rate']:6.1%} {r['mean_oos_sharpe']:14.3f}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    quick = "--quick" in sys.argv
    data = L1.download_universe(tickers=L1.UNIVERSE[:6] if quick else None)
    configs = L1.build_configs()
    if quick:
        configs = configs[::4]  # thin the grid for a fast smoke test
    df = run_sweep(data, configs)
    funnel_report(df)
