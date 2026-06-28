# Strategy Testing System

A four-layer system for testing the popular-retail spectrum of trading
strategies across a universe of ~30 liquid assets, with honest validation: a
walk-forward out-of-sample funnel, robustness checks, and a cross-sectional
momentum comparison. The design goal is to find out which "famous" strategies
actually survive out-of-sample, and to be suspicious of the ones that look too
good.

## Layers

| Layer | File | What it does |
|-------|------|--------------|
| 1 | `layer1_data_strategies.py` | Downloads daily OHLCV (yfinance, `auto_adjust=True`, 2010-2025) for ~30 assets; implements 47 strategy families across 6 categories; `build_configs()` expands them over parameter grids into **118 configs**. |
| 2 | `layer2_backtest_funnel.py` | Backtest engine, 5-window walk-forward (70% IS / 30% OOS, OOS tails stitched), full sweep over every config × asset, and the **six-filter survival funnel**. Writes `sweep_results.csv`. |
| 3 | `layer3_robustness.py` | **Parameter sensitivity** per family (mean / std / positive-fraction of OOS Sharpe across configs) and a **bootstrap stress test** (200 resamples per survivor → percentile Sharpe + worst-case drawdown → solid/fragile flag). Writes `param_sensitivity.csv`, `bootstrap_results.csv`. |
| 4 | `layer4_cross_sectional.py` | **Cross-sectional momentum** (rank assets monthly, long top third / short bottom third) at 3m / 6m / 12-1m lookbacks, scored the same way and compared head-to-head with single-asset momentum. Writes `cross_sectional_results.csv`. |

## Running

```bash
pip install -r requirements.txt

python run_all.py            # full universe + full grid, runs all four layers
python run_all.py --quick    # small universe / thinned grid smoke test

# or run layers individually (each is importable and runnable):
python layer1_data_strategies.py
python layer2_backtest_funnel.py
python layer3_robustness.py
python layer4_cross_sectional.py
```

`run_all.py` shares one data load across all layers so the universe, the sweep
results, and the data-source flag stay consistent.

## Design notes

- **No look-ahead.** Every strategy returns a daily position in {-1, 0, 1} that
  is shifted one bar, so today's position only uses data through yesterday. The
  backtest return is `position × today's return − per-side cost on turnover`,
  which is exactly "position times the next-day return" relative to the bar the
  signal was computed on.
- **The stitched out-of-sample number is the one that matters.** Each asset's
  history is split into 5 sequential windows; within each, the first 70% is
  in-sample and the last 30% out-of-sample. Only the 5 OOS tails are stitched
  together and scored. Nothing was tuned on that series.
- **The six filters** (all thresholds configurable in `layer2_backtest_funnel.py`):
  1. OOS max drawdown better than −35%
  2. OOS Sharpe above 0.5
  3. OOS Sharpe below 2.5 (above that, the *asset* did the work, not the strategy)
  4. OOS Sharpe not more than ~30% above in-sample (a big gap is the overfit signature)
  5. at least 30 trades (statistical meaningfulness)
  6. in-sample Sharpe positive
- **Transaction costs** default to 1 bp per side, raised to 10 bp per side for
  crypto.

## Data availability

The primary data source is **yfinance**. If live market data is unreachable
(e.g. a sandboxed network that blocks Yahoo Finance), the loader falls back to
**deterministic synthetic OHLCV** so the whole pipeline stays runnable for
verification. When that happens it is impossible to miss: a loud banner prints,
every report is stamped `*** SYNTHETIC DATA ***`, and each output CSV carries a
`synthetic` column. **Synthetic numbers are for plumbing only** — re-run where
Yahoo Finance is reachable to get real research numbers.

## Outputs

Running the pipeline writes (and `.gitignore`s) four CSVs:

- `sweep_results.csv` — every backtest with IS/OOS Sharpe, OOS max DD, trades, and pass/fail per filter
- `param_sensitivity.csv` — per-family sensitivity table
- `bootstrap_results.csv` — per-survivor bootstrap distribution + solid/fragile flag
- `cross_sectional_results.csv` — cross-sectional vs single-asset momentum comparison
