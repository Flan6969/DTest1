"""
Run the full four-layer strategy-testing pipeline end to end in one process.

    python run_all.py            # full universe + full grid
    python run_all.py --quick    # small universe / thinned grid smoke test

Sharing one data load keeps the universe, the SYNTHETIC flag, and the sweep
results consistent across every layer. All CSV artifacts are written to the repo
root:
    sweep_results.csv            (Layer 2)
    param_sensitivity.csv        (Layer 3)
    bootstrap_results.csv        (Layer 3)
    cross_sectional_results.csv  (Layer 4)
"""

from __future__ import annotations

import sys

import layer1_data_strategies as L1
import layer2_backtest_funnel as L2
import layer3_robustness as L3
import layer4_cross_sectional as L4


def main() -> None:
    quick = "--quick" in sys.argv

    # ---- Layer 1: data + strategies ------------------------------------- #
    tickers = L1.UNIVERSE[:8] if quick else None
    data = L1.download_universe(tickers=tickers)
    configs = L1.build_configs()
    if quick:
        configs = configs[::3]

    by_cat: dict[str, int] = {}
    for _, _, _, cat in configs:
        by_cat[cat] = by_cat.get(cat, 0) + 1
    print("\n=== LAYER 1: STRATEGY LIBRARY ===")
    print(f"  Configs: {len(configs)}  |  by category: {by_cat}")
    print(f"  Assets : {len(data)}  |  Total backtests: {len(configs) * len(data)}")

    # ---- Layer 2: sweep + funnel ---------------------------------------- #
    sweep_df = L2.run_sweep(data, configs, write_csv=True)
    L2.funnel_report(sweep_df)

    # ---- Layer 3: robustness -------------------------------------------- #
    L3.parameter_sensitivity(sweep_df)
    L3.bootstrap_stress_test(sweep_df, data,
                             n_boot=50 if quick else L3.N_BOOTSTRAP)

    # ---- Layer 4: cross-sectional momentum ------------------------------ #
    L4.cross_sectional_report(data, sweep_df)

    if L1.USING_SYNTHETIC:
        print("\n*** NOTE: this run used SYNTHETIC data (live market data was "
              "unreachable). Re-run where Yahoo Finance is reachable for real "
              "numbers. ***")


if __name__ == "__main__":
    main()
