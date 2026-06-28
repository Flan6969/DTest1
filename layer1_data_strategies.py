"""
Layer 1 - Data & Strategy Library
=================================

This is the foundation of a four-layer strategy-testing system.

It provides:
  1. DATA   - daily OHLCV for ~30 liquid assets via yfinance (auto_adjust=True),
              cached to disk, with a clearly-labelled synthetic fallback so the
              whole pipeline stays runnable when market data is unreachable.
  2. STRATEGIES - the full popular-retail spectrum (trend / meanrev / volume /
              volatility / pattern / composite). Each strategy is a function
              taking a price DataFrame plus its parameters and returning a daily
              position series in {-1, 0, 1} (long / flat / short) with NO
              look-ahead: signals are shifted one bar so today's position only
              uses data up to yesterday.
  3. build_configs() - expands each family over a small parameter grid and
              returns (name, function, params, category) tuples. The grids are
              sized so the total lands in the hundreds of configs.

Importable by Layers 2-4. Run directly to download data and print the config
count:

    python layer1_data_strategies.py
"""

from __future__ import annotations

import os
import sys
import warnings
from itertools import product

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
START_DATE = "2010-01-01"
END_DATE = "2025-01-01"
MIN_BARS = 500
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")

# Asset universe -------------------------------------------------------------
INDEX_ETFS = ["SPY", "QQQ", "IWM", "DIA"]
SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "XLY", "XLP"]
MACRO_INTL = ["GLD", "USO", "TLT", "HYG", "EFA", "EEM", "EWZ"]
CRYPTO = ["BTC-USD", "ETH-USD"]
LARGE_CAPS = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL", "META", "JPM"]

UNIVERSE = INDEX_ETFS + SECTOR_ETFS + MACRO_INTL + CRYPTO + LARGE_CAPS

# Assets that justify a higher transaction cost in later layers.
CRYPTO_ASSETS = set(CRYPTO)

# Set True once we have had to synthesise data; stamped into every report so
# synthetic results are never mistaken for real ones.
USING_SYNTHETIC = False


# --------------------------------------------------------------------------- #
# Data download (yfinance primary, cache, synthetic fallback)
# --------------------------------------------------------------------------- #
def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a yfinance frame down to clean Open/High/Low/Close/Volume."""
    if isinstance(df.columns, pd.MultiIndex):
        # single-ticker download still sometimes returns a MultiIndex
        df.columns = df.columns.get_level_values(0)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    df = df[[c for c in cols if c in df.columns]].copy()
    df = df.dropna(how="any")
    df = df[~df.index.duplicated(keep="first")]
    return df


def _download_one(ticker: str) -> pd.DataFrame | None:
    """Download a single ticker via yfinance; return None on any failure."""
    try:
        import yfinance as yf

        df = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if df is None or len(df) == 0:
            return None
        return _clean_ohlcv(df)
    except Exception as exc:  # network / parsing / proxy errors
        print(f"    ! download failed for {ticker}: {exc}")
        return None


def _synthetic_ohlcv(ticker: str) -> pd.DataFrame:
    """
    Generate realistic-looking OHLCV via geometric Brownian motion so that every
    indicator (which needs High/Low/Volume, not just Close) has sane inputs.

    Deterministic per ticker so runs are reproducible. This is a FALLBACK ONLY;
    the resulting backtest numbers are meaningless as market research and the
    pipeline loudly flags them as synthetic wherever they surface.
    """
    seed = abs(hash(ticker)) % (2**32)
    rng = np.random.default_rng(seed)

    dates = pd.bdate_range(START_DATE, END_DATE)
    n = len(dates)

    # Per-asset drift / vol, with crypto deliberately wilder.
    if ticker in CRYPTO_ASSETS:
        mu, sigma, p0 = 0.0008, 0.045, 100.0
    else:
        mu = rng.uniform(0.0001, 0.0006)
        sigma = rng.uniform(0.008, 0.022)
        p0 = rng.uniform(20, 300)

    # Add a couple of regime shifts so trend/mean-rev strategies see structure.
    rets = rng.normal(mu, sigma, n)
    for _ in range(3):
        start = rng.integers(0, n - 60)
        length = rng.integers(40, 200)
        end = min(n, start + length)
        rets[start:end] += rng.normal(0, sigma * 0.5)

    close = p0 * np.exp(np.cumsum(rets))
    close = pd.Series(close, index=dates)

    intraday = np.abs(rng.normal(0, sigma, n)) * close.values
    open_ = close.shift(1).fillna(close.iloc[0]).values
    high = np.maximum(open_, close.values) + intraday
    low = np.minimum(open_, close.values) - intraday
    low = np.maximum(low, 0.01)
    volume = rng.lognormal(15, 0.6, n).astype(np.int64)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close.values, "Volume": volume},
        index=dates,
    )
    return df


def download_universe(
    tickers: list[str] | None = None,
    use_cache: bool = True,
    allow_synthetic: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Return {ticker -> OHLCV DataFrame} for every asset with >= MIN_BARS bars.

    Order of preference per ticker: disk cache -> yfinance -> (if every live
    download fails and allow_synthetic) synthetic data.
    """
    global USING_SYNTHETIC
    if tickers is None:
        tickers = UNIVERSE
    os.makedirs(CACHE_DIR, exist_ok=True)

    data: dict[str, pd.DataFrame] = {}
    live_failures = 0
    print(f"Loading {len(tickers)} assets ({START_DATE} -> {END_DATE})...")

    for ticker in tickers:
        cache_path = os.path.join(CACHE_DIR, f"{ticker.replace('-', '_')}.csv")

        df = None
        if use_cache and os.path.exists(cache_path):
            try:
                df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                df = _clean_ohlcv(df)
            except Exception:
                df = None

        if df is None or len(df) < MIN_BARS:
            df = _download_one(ticker)
            if df is not None and len(df) >= MIN_BARS and use_cache:
                df.to_csv(cache_path)
            elif df is None:
                live_failures += 1

        if df is not None and len(df) >= MIN_BARS:
            data[ticker] = df
        elif df is not None:
            print(f"    - skipping {ticker}: only {len(df)} bars (< {MIN_BARS})")

    # If we got nothing live, fall back to synthetic so the pipeline is runnable.
    if len(data) == 0 and allow_synthetic:
        USING_SYNTHETIC = True
        print(
            "\n"
            "############################################################\n"
            "# WARNING: live market data was unreachable.               #\n"
            "# Falling back to SYNTHETIC data so the pipeline can run.   #\n"
            "# All results below are for plumbing/verification ONLY and  #\n"
            "# are stamped SYNTHETIC. Re-run where Yahoo Finance is      #\n"
            "# reachable to get real numbers.                            #\n"
            "############################################################\n"
        )
        for ticker in tickers:
            df = _synthetic_ohlcv(ticker)
            if len(df) >= MIN_BARS:
                data[ticker] = df

    print(f"Loaded {len(data)} assets "
          f"({'SYNTHETIC' if USING_SYNTHETIC else 'live/cached'}).")
    return data


# --------------------------------------------------------------------------- #
# Indicator helpers
# --------------------------------------------------------------------------- #
def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _wma(s: pd.Series, n: int) -> pd.Series:
    weights = np.arange(1, n + 1)
    return s.rolling(n).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def _rsi(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _true_range(df: pd.DataFrame) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    return _true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _macd(close: pd.Series, fast: int, slow: int, signal: int):
    macd = _ema(close, fast) - _ema(close, slow)
    sig = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return macd, sig


def _stoch_k(df: pd.DataFrame, n: int) -> pd.Series:
    ll = df["Low"].rolling(n).min()
    hh = df["High"].rolling(n).max()
    return 100 * (df["Close"] - ll) / (hh - ll).replace(0, np.nan)


def _cci(df: pd.DataFrame, n: int) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    sma = tp.rolling(n).mean()
    mad = tp.rolling(n).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - sma) / (0.015 * mad.replace(0, np.nan))


def _adx(df: pd.DataFrame, n: int):
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = _atr(df, n)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / n, adjust=False).mean()
    return adx, plus_di, minus_di


def _finalize(signal: pd.Series, index: pd.Index) -> pd.Series:
    """
    Turn a raw signal into a no-look-ahead position series:
      * coerce to {-1, 0, 1}
      * shift one bar (today's position uses only data up to yesterday)
      * reindex to the price frame and fill gaps flat.
    """
    pos = signal.reindex(index).clip(-1, 1).round()
    pos = pos.shift(1).fillna(0.0)
    return pos.astype(float)


# --------------------------------------------------------------------------- #
# TREND strategies
# --------------------------------------------------------------------------- #
def ma_crossover(df, fast=20, slow=50):
    f, s = _sma(df["Close"], fast), _sma(df["Close"], slow)
    return _finalize(np.sign(f - s), df.index)


def ts_momentum(df, lookback=126):
    mom = df["Close"] / df["Close"].shift(lookback) - 1
    return _finalize(np.sign(mom), df.index)


def roc_momentum(df, lookback=63, thresh=0.0):
    roc = df["Close"].pct_change(lookback)
    sig = pd.Series(np.where(roc > thresh, 1, np.where(roc < -thresh, -1, 0)), index=df.index)
    return _finalize(sig, df.index)


def macd_trend(df, fast=12, slow=26, signal=9):
    macd, sig = _macd(df["Close"], fast, slow, signal)
    return _finalize(np.sign(macd - sig), df.index)


def donchian_breakout(df, n=20):
    hh = df["High"].rolling(n).max().shift(1)
    ll = df["Low"].rolling(n).min().shift(1)
    sig = pd.Series(np.nan, index=df.index)
    sig[df["Close"] > hh] = 1
    sig[df["Close"] < ll] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


def bollinger_breakout(df, n=20, k=2.0):
    ma = _sma(df["Close"], n)
    sd = df["Close"].rolling(n).std()
    upper, lower = ma + k * sd, ma - k * sd
    sig = pd.Series(np.nan, index=df.index)
    sig[df["Close"] > upper] = 1
    sig[df["Close"] < lower] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


def supertrend(df, n=10, mult=3.0):
    atr = _atr(df, n)
    hl2 = (df["High"] + df["Low"]) / 2
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    close = df["Close"]
    direction = pd.Series(1, index=df.index)
    for i in range(1, len(df)):
        if close.iloc[i] > upper.iloc[i - 1]:
            direction.iloc[i] = 1
        elif close.iloc[i] < lower.iloc[i - 1]:
            direction.iloc[i] = -1
        else:
            direction.iloc[i] = direction.iloc[i - 1]
    return _finalize(direction, df.index)


def parabolic_sar(df, af_step=0.02, af_max=0.2):
    high, low = df["High"].values, df["Low"].values
    n = len(df)
    psar = np.zeros(n)
    trend = np.ones(n)
    af = af_step
    ep = high[0]
    psar[0] = low[0]
    for i in range(1, n):
        psar[i] = psar[i - 1] + af * (ep - psar[i - 1])
        if trend[i - 1] > 0:
            if low[i] < psar[i]:
                trend[i], psar[i], ep, af = -1, ep, low[i], af_step
            else:
                trend[i] = 1
                if high[i] > ep:
                    ep, af = high[i], min(af + af_step, af_max)
        else:
            if high[i] > psar[i]:
                trend[i], psar[i], ep, af = 1, ep, high[i], af_step
            else:
                trend[i] = -1
                if low[i] < ep:
                    ep, af = low[i], min(af + af_step, af_max)
    return _finalize(pd.Series(trend, index=df.index), df.index)


def adx_trend(df, n=14, thresh=25):
    adx, plus_di, minus_di = _adx(df, n)
    sig = pd.Series(0, index=df.index)
    sig[(adx > thresh) & (plus_di > minus_di)] = 1
    sig[(adx > thresh) & (minus_di > plus_di)] = -1
    return _finalize(sig, df.index)


def ichimoku(df, conv=9, base=26, span_b=52):
    high, low = df["High"], df["Low"]
    conv_line = (high.rolling(conv).max() + low.rolling(conv).min()) / 2
    base_line = (high.rolling(base).max() + low.rolling(base).min()) / 2
    span_a = ((conv_line + base_line) / 2).shift(base)
    span_b_line = ((high.rolling(span_b).max() + low.rolling(span_b).min()) / 2).shift(base)
    cloud_top = pd.concat([span_a, span_b_line], axis=1).max(axis=1)
    cloud_bot = pd.concat([span_a, span_b_line], axis=1).min(axis=1)
    sig = pd.Series(0, index=df.index)
    sig[df["Close"] > cloud_top] = 1
    sig[df["Close"] < cloud_bot] = -1
    return _finalize(sig, df.index)


def linreg_slope(df, n=30):
    x = np.arange(n)
    xm = x - x.mean()
    denom = (xm**2).sum()

    def slope(y):
        return np.dot(xm, y - y.mean()) / denom

    sl = df["Close"].rolling(n).apply(slope, raw=True)
    return _finalize(np.sign(sl), df.index)


def aroon(df, n=25):
    high, low = df["High"], df["Low"]
    aroon_up = high.rolling(n + 1).apply(lambda x: (n - np.argmax(x)) / n * 100, raw=True)
    aroon_dn = low.rolling(n + 1).apply(lambda x: (n - np.argmin(x)) / n * 100, raw=True)
    return _finalize(np.sign(aroon_up - aroon_dn), df.index)


def vortex(df, n=14):
    tr = _true_range(df)
    vp = (df["High"] - df["Low"].shift(1)).abs()
    vm = (df["Low"] - df["High"].shift(1)).abs()
    vip = vp.rolling(n).sum() / tr.rolling(n).sum()
    vim = vm.rolling(n).sum() / tr.rolling(n).sum()
    return _finalize(np.sign(vip - vim), df.index)


def trix(df, n=15):
    e1 = _ema(df["Close"], n)
    e2 = _ema(e1, n)
    e3 = _ema(e2, n)
    tr = e3.pct_change()
    return _finalize(np.sign(tr), df.index)


def hull_ma(df, n=20):
    half = max(int(n / 2), 1)
    sqrt_n = max(int(np.sqrt(n)), 1)
    hull = _wma(2 * _wma(df["Close"], half) - _wma(df["Close"], n), sqrt_n)
    return _finalize(np.sign(hull.diff()), df.index)


def kama(df, n=10, fast=2, slow=30):
    close = df["Close"]
    change = (close - close.shift(n)).abs()
    volatility = close.diff().abs().rolling(n).sum()
    er = change / volatility.replace(0, np.nan)
    sc = (er * (2 / (fast + 1) - 2 / (slow + 1)) + 2 / (slow + 1)) ** 2
    kama_vals = pd.Series(index=close.index, dtype=float)
    kama_vals.iloc[0] = close.iloc[0]
    for i in range(1, len(close)):
        prev = kama_vals.iloc[i - 1]
        s = sc.iloc[i]
        if np.isnan(s) or np.isnan(prev):
            kama_vals.iloc[i] = close.iloc[i]
        else:
            kama_vals.iloc[i] = prev + s * (close.iloc[i] - prev)
    return _finalize(np.sign(close - kama_vals), df.index)


def turtle(df, entry=20, exit_n=10):
    entry_hi = df["High"].rolling(entry).max().shift(1)
    entry_lo = df["Low"].rolling(entry).min().shift(1)
    exit_hi = df["High"].rolling(exit_n).max().shift(1)
    exit_lo = df["Low"].rolling(exit_n).min().shift(1)
    pos = pd.Series(0.0, index=df.index)
    state = 0
    c = df["Close"].values
    for i in range(len(df)):
        if state == 0:
            if c[i] > (entry_hi.iloc[i] if not np.isnan(entry_hi.iloc[i]) else np.inf):
                state = 1
            elif c[i] < (entry_lo.iloc[i] if not np.isnan(entry_lo.iloc[i]) else -np.inf):
                state = -1
        elif state == 1 and c[i] < (exit_lo.iloc[i] if not np.isnan(exit_lo.iloc[i]) else -np.inf):
            state = 0
        elif state == -1 and c[i] > (exit_hi.iloc[i] if not np.isnan(exit_hi.iloc[i]) else np.inf):
            state = 0
        pos.iloc[i] = state
    return _finalize(pos, df.index)


def dual_momentum(df, lookback=252):
    """Absolute-momentum gate: long only if trailing return positive, else flat."""
    mom = df["Close"] / df["Close"].shift(lookback) - 1
    sig = pd.Series(np.where(mom > 0, 1, 0), index=df.index)
    return _finalize(sig, df.index)


def elder_ray(df, n=13):
    ema = _ema(df["Close"], n)
    bull = df["High"] - ema
    bear = df["Low"] - ema
    sig = pd.Series(0, index=df.index)
    sig[(bull > 0) & (ema.diff() > 0)] = 1
    sig[(bear < 0) & (ema.diff() < 0)] = -1
    return _finalize(sig, df.index)


# --------------------------------------------------------------------------- #
# MEAN REVERSION strategies
# --------------------------------------------------------------------------- #
def rsi_revert(df, n=14, low=30, high=70):
    rsi = _rsi(df["Close"], n)
    sig = pd.Series(np.nan, index=df.index)
    sig[rsi < low] = 1
    sig[rsi > high] = -1
    sig[(rsi > 50 - 5) & (rsi < 50 + 5)] = 0
    return _finalize(sig.ffill().fillna(0), df.index)


def bollinger_revert(df, n=20, k=2.0):
    ma = _sma(df["Close"], n)
    sd = df["Close"].rolling(n).std()
    sig = pd.Series(np.nan, index=df.index)
    sig[df["Close"] < ma - k * sd] = 1
    sig[df["Close"] > ma + k * sd] = -1
    sig[(df["Close"] - ma).abs() < 0.2 * sd] = 0
    return _finalize(sig.ffill().fillna(0), df.index)


def zscore_revert(df, n=20, z=1.5):
    ma = _sma(df["Close"], n)
    sd = df["Close"].rolling(n).std()
    zscore = (df["Close"] - ma) / sd.replace(0, np.nan)
    sig = pd.Series(np.nan, index=df.index)
    sig[zscore < -z] = 1
    sig[zscore > z] = -1
    sig[zscore.abs() < 0.25] = 0
    return _finalize(sig.ffill().fillna(0), df.index)


def stochastic_revert(df, n=14, low=20, high=80):
    k = _stoch_k(df, n).rolling(3).mean()
    sig = pd.Series(np.nan, index=df.index)
    sig[k < low] = 1
    sig[k > high] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


def cci_revert(df, n=20, thresh=100):
    cci = _cci(df, n)
    sig = pd.Series(np.nan, index=df.index)
    sig[cci < -thresh] = 1
    sig[cci > thresh] = -1
    sig[cci.abs() < 20] = 0
    return _finalize(sig.ffill().fillna(0), df.index)


def williams_r(df, n=14, low=-80, high=-20):
    hh = df["High"].rolling(n).max()
    ll = df["Low"].rolling(n).min()
    wr = -100 * (hh - df["Close"]) / (hh - ll).replace(0, np.nan)
    sig = pd.Series(np.nan, index=df.index)
    sig[wr < low] = 1
    sig[wr > high] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


def keltner_revert(df, n=20, mult=2.0):
    ma = _ema(df["Close"], n)
    atr = _atr(df, n)
    sig = pd.Series(np.nan, index=df.index)
    sig[df["Close"] < ma - mult * atr] = 1
    sig[df["Close"] > ma + mult * atr] = -1
    sig[(df["Close"] - ma).abs() < 0.2 * atr] = 0
    return _finalize(sig.ffill().fillna(0), df.index)


def vwap_revert(df, n=20, band=0.02):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    pv = (tp * df["Volume"]).rolling(n).sum()
    vol = df["Volume"].rolling(n).sum()
    vwap = pv / vol.replace(0, np.nan)
    dev = (df["Close"] - vwap) / vwap
    sig = pd.Series(np.nan, index=df.index)
    sig[dev < -band] = 1
    sig[dev > band] = -1
    sig[dev.abs() < band * 0.25] = 0
    return _finalize(sig.ffill().fillna(0), df.index)


def percent_b(df, n=20, k=2.0):
    ma = _sma(df["Close"], n)
    sd = df["Close"].rolling(n).std()
    pb = (df["Close"] - (ma - k * sd)) / ((2 * k * sd).replace(0, np.nan))
    sig = pd.Series(np.nan, index=df.index)
    sig[pb < 0] = 1
    sig[pb > 1] = -1
    sig[(pb > 0.45) & (pb < 0.55)] = 0
    return _finalize(sig.ffill().fillna(0), df.index)


def connors_rsi(df, rsi_n=3, streak_n=2, low=20, high=80):
    rsi = _rsi(df["Close"], rsi_n)
    streak = pd.Series(0, index=df.index)
    chg = df["Close"].diff()
    s = 0
    for i in range(1, len(df)):
        if chg.iloc[i] > 0:
            s = s + 1 if s >= 0 else 1
        elif chg.iloc[i] < 0:
            s = s - 1 if s <= 0 else -1
        else:
            s = 0
        streak.iloc[i] = s
    streak_rsi = _rsi(streak.astype(float), streak_n)
    crsi = (rsi + streak_rsi) / 2
    sig = pd.Series(np.nan, index=df.index)
    sig[crsi < low] = 1
    sig[crsi > high] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


def ultimate_oscillator(df, low=30, high=70):
    bp = df["Close"] - pd.concat([df["Low"], df["Close"].shift(1)], axis=1).min(axis=1)
    tr = _true_range(df)
    avg7 = bp.rolling(7).sum() / tr.rolling(7).sum()
    avg14 = bp.rolling(14).sum() / tr.rolling(14).sum()
    avg28 = bp.rolling(28).sum() / tr.rolling(28).sum()
    uo = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7
    sig = pd.Series(np.nan, index=df.index)
    sig[uo < low] = 1
    sig[uo > high] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


def gap_fade(df, gap=0.01):
    prev_close = df["Close"].shift(1)
    gap_pct = (df["Open"] - prev_close) / prev_close
    sig = pd.Series(0, index=df.index)
    sig[gap_pct > gap] = -1   # gap up -> fade short
    sig[gap_pct < -gap] = 1   # gap down -> fade long
    return _finalize(sig, df.index)


# --------------------------------------------------------------------------- #
# VOLUME strategies
# --------------------------------------------------------------------------- #
def _obv(df):
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def obv_trend(df, n=20):
    obv = _obv(df)
    return _finalize(np.sign(obv - obv.rolling(n).mean()), df.index)


def chaikin_money_flow(df, n=20, thresh=0.05):
    hl = (df["High"] - df["Low"]).replace(0, np.nan)
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / hl
    mfv = mfm * df["Volume"]
    cmf = mfv.rolling(n).sum() / df["Volume"].rolling(n).sum()
    sig = pd.Series(0, index=df.index)
    sig[cmf > thresh] = 1
    sig[cmf < -thresh] = -1
    return _finalize(sig, df.index)


def money_flow_index(df, n=14, low=20, high=80):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    rmf = tp * df["Volume"]
    pos_flow = rmf.where(tp > tp.shift(1), 0).rolling(n).sum()
    neg_flow = rmf.where(tp < tp.shift(1), 0).rolling(n).sum()
    mfi = 100 - 100 / (1 + pos_flow / neg_flow.replace(0, np.nan))
    sig = pd.Series(np.nan, index=df.index)
    sig[mfi < low] = 1
    sig[mfi > high] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


def volume_surge(df, n=20, mult=2.0):
    avg_vol = df["Volume"].rolling(n).mean()
    surge = df["Volume"] > mult * avg_vol
    sig = pd.Series(0, index=df.index)
    sig[surge & (df["Close"] > df["Open"])] = 1
    sig[surge & (df["Close"] < df["Open"])] = -1
    return _finalize(sig, df.index)


def force_index(df, n=13):
    fi = (df["Close"].diff() * df["Volume"]).ewm(span=n, adjust=False).mean()
    return _finalize(np.sign(fi), df.index)


def chaikin_oscillator(df, fast=3, slow=10):
    hl = (df["High"] - df["Low"]).replace(0, np.nan)
    adl = (((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / hl * df["Volume"]).cumsum()
    osc = _ema(adl, fast) - _ema(adl, slow)
    return _finalize(np.sign(osc), df.index)


# --------------------------------------------------------------------------- #
# VOLATILITY strategies
# --------------------------------------------------------------------------- #
def atr_breakout(df, n=14, mult=1.5):
    atr = _atr(df, n)
    upper = df["Close"].shift(1) + mult * atr
    lower = df["Close"].shift(1) - mult * atr
    sig = pd.Series(np.nan, index=df.index)
    sig[df["Close"] > upper] = 1
    sig[df["Close"] < lower] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


def volatility_breakout(df, n=20, k=0.5):
    """Larry Williams style: breakout of prior range scaled by k."""
    rng = (df["High"] - df["Low"]).rolling(n).mean()
    upper = df["Open"] + k * rng
    lower = df["Open"] - k * rng
    sig = pd.Series(0, index=df.index)
    sig[df["High"] > upper] = 1
    sig[df["Low"] < lower] = -1
    return _finalize(sig, df.index)


def squeeze_breakout(df, n=20, bb_k=2.0, kc_mult=1.5):
    ma = _sma(df["Close"], n)
    sd = df["Close"].rolling(n).std()
    bb_up, bb_lo = ma + bb_k * sd, ma - bb_k * sd
    atr = _atr(df, n)
    kc_up, kc_lo = ma + kc_mult * atr, ma - kc_mult * atr
    squeeze_on = (bb_up < kc_up) & (bb_lo > kc_lo)
    fired = squeeze_on.shift(1) & ~squeeze_on
    sig = pd.Series(np.nan, index=df.index)
    sig[fired & (df["Close"] > ma)] = 1
    sig[fired & (df["Close"] < ma)] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


# --------------------------------------------------------------------------- #
# PATTERN strategies
# --------------------------------------------------------------------------- #
def engulfing(df, **_):
    o, c = df["Open"], df["Close"]
    po, pc = o.shift(1), c.shift(1)
    bull = (c > o) & (pc < po) & (c >= po) & (o <= pc)
    bear = (c < o) & (pc > po) & (c <= po) & (o >= pc)
    sig = pd.Series(0, index=df.index)
    sig[bull] = 1
    sig[bear] = -1
    return _finalize(sig, df.index)


def three_bar_reversal(df, **_):
    c = df["Close"]
    down3 = (c.shift(2) > c.shift(1)) & (c.shift(1) > c)
    up3 = (c.shift(2) < c.shift(1)) & (c.shift(1) < c)
    sig = pd.Series(0, index=df.index)
    sig[down3 & (c > c.shift(1))] = 1
    sig[up3 & (c < c.shift(1))] = -1
    return _finalize(sig, df.index)


def higher_highs_lows(df, n=10):
    hh = df["High"].rolling(n).max()
    ll = df["Low"].rolling(n).min()
    sig = pd.Series(0, index=df.index)
    sig[(df["High"] >= hh) & (df["Low"] > ll.shift(1))] = 1
    sig[(df["Low"] <= ll) & (df["High"] < hh.shift(1))] = -1
    return _finalize(sig.replace(0, np.nan).ffill().fillna(0), df.index)


def pivot_bounce(df, n=5):
    pivot = (df["High"].shift(1) + df["Low"].shift(1) + df["Close"].shift(1)) / 3
    r1 = 2 * pivot - df["Low"].shift(1)
    s1 = 2 * pivot - df["High"].shift(1)
    sig = pd.Series(np.nan, index=df.index)
    sig[df["Low"] <= s1] = 1
    sig[df["High"] >= r1] = -1
    return _finalize(sig.ffill().fillna(0), df.index)


# --------------------------------------------------------------------------- #
# COMPOSITE strategies
# --------------------------------------------------------------------------- #
def macd_rsi_confirm(df, fast=12, slow=26, signal=9, rsi_n=14):
    macd, sig_line = _macd(df["Close"], fast, slow, signal)
    rsi = _rsi(df["Close"], rsi_n)
    sig = pd.Series(0, index=df.index)
    sig[(macd > sig_line) & (rsi > 50)] = 1
    sig[(macd < sig_line) & (rsi < 50)] = -1
    return _finalize(sig, df.index)


def triple_screen(df, trend_n=126, macd_fast=12, macd_slow=26, macd_sig=9):
    long_trend = np.sign(_ema(df["Close"], trend_n).diff())
    macd, sig_line = _macd(df["Close"], macd_fast, macd_slow, macd_sig)
    hist = macd - sig_line
    sig = pd.Series(0, index=df.index)
    sig[(long_trend > 0) & (hist > hist.shift(1))] = 1
    sig[(long_trend < 0) & (hist < hist.shift(1))] = -1
    return _finalize(sig, df.index)


def chandelier(df, n=22, mult=3.0):
    atr = _atr(df, n)
    long_stop = df["High"].rolling(n).max() - mult * atr
    short_stop = df["Low"].rolling(n).min() + mult * atr
    direction = pd.Series(1, index=df.index)
    c = df["Close"]
    for i in range(1, len(df)):
        if c.iloc[i] > short_stop.iloc[i - 1]:
            direction.iloc[i] = 1
        elif c.iloc[i] < long_stop.iloc[i - 1]:
            direction.iloc[i] = -1
        else:
            direction.iloc[i] = direction.iloc[i - 1]
    return _finalize(direction, df.index)


# --------------------------------------------------------------------------- #
# Configuration grid
# --------------------------------------------------------------------------- #
def _grid(func, category, **param_lists):
    """Expand a dict of {param: [values]} into a list of param dicts."""
    keys = list(param_lists.keys())
    combos = []
    for values in product(*param_lists.values()):
        combos.append((func, category, dict(zip(keys, values))))
    return combos


def build_configs() -> list[tuple]:
    """
    Return a list of (name, function, params, category) tuples covering every
    family over a small parameter grid. Sized so the total lands in the hundreds.
    """
    specs: list[tuple] = []

    # ----- TREND --------------------------------------------------------- #
    specs += _grid(ma_crossover, "trend",
                   fast=[10, 20, 50], slow=[50, 100, 200])
    specs += _grid(ts_momentum, "trend", lookback=[42, 63, 126, 252])
    specs += _grid(roc_momentum, "trend", lookback=[21, 63, 126], thresh=[0.0, 0.02])
    specs += _grid(macd_trend, "trend",
                   fast=[8, 12], slow=[21, 26], signal=[9])
    specs += _grid(donchian_breakout, "trend", n=[20, 55])
    specs += _grid(bollinger_breakout, "trend", n=[20, 50], k=[2.0, 2.5])
    specs += _grid(supertrend, "trend", n=[10], mult=[2.0, 3.0])
    specs += _grid(parabolic_sar, "trend", af_step=[0.02], af_max=[0.2])
    specs += _grid(adx_trend, "trend", n=[14], thresh=[20, 25])
    specs += _grid(ichimoku, "trend", conv=[9], base=[26, 52])
    specs += _grid(linreg_slope, "trend", n=[20, 40, 60])
    specs += _grid(aroon, "trend", n=[14, 25])
    specs += _grid(vortex, "trend", n=[14, 21])
    specs += _grid(trix, "trend", n=[9, 15])
    specs += _grid(hull_ma, "trend", n=[16, 25])
    specs += _grid(kama, "trend", n=[10, 20], fast=[2], slow=[30])
    specs += _grid(turtle, "trend", entry=[20, 55], exit_n=[10, 20])
    specs += _grid(dual_momentum, "trend", lookback=[126, 252])
    specs += _grid(elder_ray, "trend", n=[13, 21])

    # ----- MEAN REVERSION ------------------------------------------------ #
    specs += _grid(rsi_revert, "meanrev", n=[2, 14], low=[10, 30], high=[70, 90])
    specs += _grid(bollinger_revert, "meanrev", n=[20, 50], k=[2.0, 2.5])
    specs += _grid(zscore_revert, "meanrev", n=[20, 40], z=[1.5, 2.0])
    specs += _grid(stochastic_revert, "meanrev", n=[14], low=[20], high=[80])
    specs += _grid(cci_revert, "meanrev", n=[20], thresh=[100, 150])
    specs += _grid(williams_r, "meanrev", n=[10, 14])
    specs += _grid(keltner_revert, "meanrev", n=[20], mult=[2.0, 2.5])
    specs += _grid(vwap_revert, "meanrev", n=[20], band=[0.02, 0.04])
    specs += _grid(percent_b, "meanrev", n=[20], k=[2.0])
    specs += _grid(connors_rsi, "meanrev", rsi_n=[3], low=[10, 20], high=[80, 90])
    specs += _grid(ultimate_oscillator, "meanrev", low=[30], high=[70])
    specs += _grid(gap_fade, "meanrev", gap=[0.005, 0.01, 0.02])

    # ----- VOLUME -------------------------------------------------------- #
    specs += _grid(obv_trend, "volume", n=[20, 50])
    specs += _grid(chaikin_money_flow, "volume", n=[20], thresh=[0.05, 0.1])
    specs += _grid(money_flow_index, "volume", n=[14], low=[20], high=[80])
    specs += _grid(volume_surge, "volume", n=[20], mult=[1.5, 2.0])
    specs += _grid(force_index, "volume", n=[13, 21])
    specs += _grid(chaikin_oscillator, "volume", fast=[3], slow=[10])

    # ----- VOLATILITY ---------------------------------------------------- #
    specs += _grid(atr_breakout, "volatility", n=[14], mult=[1.0, 1.5, 2.0])
    specs += _grid(volatility_breakout, "volatility", n=[20], k=[0.4, 0.6])
    specs += _grid(squeeze_breakout, "volatility", n=[20], bb_k=[2.0], kc_mult=[1.5])

    # ----- PATTERN ------------------------------------------------------- #
    specs += _grid(engulfing, "pattern", dummy=[0])
    specs += _grid(three_bar_reversal, "pattern", dummy=[0])
    specs += _grid(higher_highs_lows, "pattern", n=[10, 20])
    specs += _grid(pivot_bounce, "pattern", n=[5, 10])

    # ----- COMPOSITE ----------------------------------------------------- #
    specs += _grid(macd_rsi_confirm, "composite", fast=[12], slow=[26], rsi_n=[14])
    specs += _grid(triple_screen, "composite", trend_n=[63, 126])
    specs += _grid(chandelier, "composite", n=[22], mult=[2.0, 3.0])

    # ----- Name each config ---------------------------------------------- #
    configs = []
    for func, category, params in specs:
        # 'dummy' is only used so a no-parameter pattern still has one grid row.
        clean = {k: v for k, v in params.items() if k != "dummy"}
        if clean:
            pstr = "_".join(f"{k}{v}" for k, v in clean.items())
            name = f"{func.__name__}__{pstr}"
        else:
            name = func.__name__
        configs.append((name, func, clean, category))
    return configs


def family_of(name: str) -> str:
    """Family = strategy function name (everything before the parameter suffix)."""
    return name.split("__")[0]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    quick = "--quick" in sys.argv
    data = download_universe(
        tickers=UNIVERSE[:4] if quick else None,
        use_cache=True,
    )
    configs = build_configs()

    # Tally configs by category.
    by_cat: dict[str, int] = {}
    for _, _, _, cat in configs:
        by_cat[cat] = by_cat.get(cat, 0) + 1

    print("\n=== STRATEGY LIBRARY ===")
    families = sorted({family_of(n) for n, _, _, _ in configs})
    print(f"Families implemented : {len(families)}")
    for cat in ["trend", "meanrev", "volume", "volatility", "pattern", "composite"]:
        print(f"  {cat:11s}: {by_cat.get(cat, 0):4d} configs")
    print(f"TOTAL CONFIGS        : {len(configs)}")
    print(f"Assets loaded        : {len(data)}")
    print(f"=> {len(configs) * len(data)} total backtests in the full sweep")
