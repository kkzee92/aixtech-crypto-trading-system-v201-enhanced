"""Multi-factor adaptive trading strategies per asset class (v201-enhanced)."""
import numpy as np
import pandas as pd
from typing import Dict, List, Any

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def _macd_hist(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    return macd - macd.ewm(span=signal, adjust=False).mean()

def _bb_percent_b(series: pd.Series, period: int = 20, std: float = 2.0) -> pd.Series:
    sma = series.rolling(period).mean()
    std_dev = series.rolling(period).std()
    upper = sma + std * std_dev
    lower = sma - std * std_dev
    return (series - lower) / (upper - lower).replace(0, np.nan)

def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def _adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100 * pd.Series(plus_dm).rolling(period).mean() / atr
    minus_di = 100 * pd.Series(minus_dm).rolling(period).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(period).mean()

def _trix(close: pd.Series, period: int = 15) -> pd.Series:
    ema1 = close.ewm(span=period, adjust=False).mean()
    ema2 = ema1.ewm(span=period, adjust=False).mean()
    ema3 = ema2.ewm(span=period, adjust=False).mean()
    return ema3.pct_change() * 100

def _dpo(close: pd.Series, period: int = 20) -> pd.Series:
    shift = period // 2 + 1
    sma = close.rolling(period).mean()
    return close.shift(shift) - sma

def _mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> pd.Series:
    typical = (high + low + close) / 3
    money_flow = typical * volume
    positive = money_flow.where(typical > typical.shift(), 0).rolling(period).sum()
    negative = money_flow.where(typical < typical.shift(), 0).rolling(period).sum()
    mfr = positive / negative.replace(0, np.nan)
    return 100 - (100 / (1 + mfr))

def _vwap_proxy(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    typical = (high + low + close) / 3
    return (typical * volume).cumsum() / volume.cumsum().replace(0, np.nan)

def _stoch_rsi(close: pd.Series, rsi_period: int = 14, stoch_period: int = 14) -> pd.Series:
    rsi = _rsi(close, rsi_period)
    min_rsi = rsi.rolling(stoch_period).min()
    max_rsi = rsi.rolling(stoch_period).max()
    return (rsi - min_rsi) / (max_rsi - min_rsi).replace(0, np.nan)

def _ultimate_osc(high: pd.Series, low: pd.Series, close: pd.Series, p1: int = 7, p2: int = 14, p3: int = 28) -> pd.Series:
    bp = close - pd.concat([low, close.shift()], axis=1).min(axis=1)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    avg1 = bp.rolling(p1).sum() / tr.rolling(p1).sum()
    avg2 = bp.rolling(p2).sum() / tr.rolling(p2).sum()
    avg3 = bp.rolling(p3).sum() / tr.rolling(p3).sum()
    return 100 * (4 * avg1 + 2 * avg2 + avg3) / 7

def _supertrend_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, mult: float = 3.0) -> pd.Series:
    atr = _atr(high, low, close, period)
    hl2 = (high + low) / 2
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    # Simplified direction proxy
    return np.where(close > upper.shift(), 1, np.where(close < lower.shift(), -1, 0))

def _hull_ma(close: pd.Series, period: int = 20) -> pd.Series:
    wma_half = close.rolling(period // 2).mean() * 2
    wma_full = close.rolling(period).mean()
    raw = wma_half - wma_full
    return raw.rolling(int(np.sqrt(period))).mean()

def _tema(close: pd.Series, period: int = 20) -> pd.Series:
    ema1 = close.ewm(span=period, adjust=False).mean()
    ema2 = ema1.ewm(span=period, adjust=False).mean()
    ema3 = ema2.ewm(span=period, adjust=False).mean()
    return 3 * ema1 - 3 * ema2 + ema3

def _awesome_oscillator(high: pd.Series, low: pd.Series) -> pd.Series:
    median = (high + low) / 2
    return median.rolling(5).mean() - median.rolling(34).mean()

def _accelerator_oscillator(high: pd.Series, low: pd.Series) -> pd.Series:
    ao = _awesome_oscillator(high, low)
    return ao - ao.rolling(5).mean()

def _chaikin_oscillator(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
    adl = (((close - low) - (high - close)) / (high - low).replace(0, np.nan) * volume).cumsum()
    return adl.ewm(span=3).mean() - adl.ewm(span=10).mean()

def _eom_proxy(high: pd.Series, low: pd.Series, volume: pd.Series, period: int = 14) -> pd.Series:
    mid_move = ((high + low) / 2).diff()
    box_ratio = (volume / 100000000) / (high - low).replace(0, np.nan)
    return (mid_move / box_ratio.replace(0, np.nan)).rolling(period).mean()

def _force_index_proxy(close: pd.Series, volume: pd.Series, period: int = 13) -> pd.Series:
    return (close.diff() * volume).ewm(span=period).mean()

def _mass_index_proxy(high: pd.Series, low: pd.Series, period: int = 25) -> pd.Series:
    range_ = high - low
    ema9 = range_.ewm(span=9).mean()
    ema9_2 = ema9.ewm(span=9).mean()
    return (ema9 / ema9_2.replace(0, np.nan)).rolling(period).sum()

def _multi_horizon_trend(close: pd.Series) -> Dict[str, float]:
    periods = [5, 10, 20, 50, 100, 200]
    trends = {}
    for p in periods:
        if len(close) > p:
            sma = close.rolling(p).mean().iloc[-1]
            ema = close.ewm(span=p).mean().iloc[-1]
            hull = _hull_ma(close, p).iloc[-1] if p >= 10 else sma
            tema = _tema(close, p).iloc[-1] if p >= 10 else sma
            trends[f"sma_{p}"] = (close.iloc[-1] - sma) / sma if sma != 0 else 0
            trends[f"ema_{p}"] = (close.iloc[-1] - ema) / ema if ema != 0 else 0
            trends[f"hull_{p}"] = (close.iloc[-1] - hull) / hull if hull != 0 else 0
            trends[f"tema_{p}"] = (close.iloc[-1] - tema) / tema if tema != 0 else 0
        else:
            trends[f"sma_{p}"] = 0
            trends[f"ema_{p}"] = 0
            trends[f"hull_{p}"] = 0
            trends[f"tema_{p}"] = 0
    return trends

def _regime(df: pd.DataFrame) -> str:
    atr = _atr(df["high"], df["low"], df["close"]).iloc[-1]
    atr_pct = atr / df["close"].iloc[-1] if df["close"].iloc[-1] != 0 else 0
    ret_vol = df["close"].pct_change().std()
    adx_val = _adx(df["high"], df["low"], df["close"]).iloc[-1]
    if atr_pct > 0.04 or ret_vol > 0.03:
        return "high_vol"
    if adx_val > 25 and atr_pct > 0.015:
        return "volatile_trending"
    if adx_val > 20:
        return "trending"
    return "ranging"

def generate_signals(df: pd.DataFrame, asset_class: str = "major") -> List[Dict[str, Any]]:
    """Generate multi-factor adaptive signals for the given asset class."""
    if len(df) < 50:
        return []
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rsi = _rsi(close).iloc[-1]
    macd_h = _macd_hist(close).iloc[-1]
    bb_b = _bb_percent_b(close).iloc[-1]
    atr = _atr(high, low, close).iloc[-1]
    adx = _adx(high, low, close).iloc[-1]
    force = _force_index_proxy(close, volume).iloc[-1]
    mass = _mass_index_proxy(high, low).iloc[-1]
    ao = _awesome_oscillator(high, low).iloc[-1]
    ac = _accelerator_oscillator(high, low).iloc[-1]
    chaikin = _chaikin_oscillator(high, low, close, volume).iloc[-1]
    eom = _eom_proxy(high, low, volume).iloc[-1]
    trix = _trix(close).iloc[-1]
    dpo = _dpo(close).iloc[-1]
    mfi = _mfi(high, low, close, volume).iloc[-1]
    vwap = _vwap_proxy(high, low, close, volume).iloc[-1]
    vwap_dev = (close.iloc[-1] - vwap) / vwap if vwap else 0
    stoch_rsi = _stoch_rsi(close).iloc[-1]
    ult_osc = _ultimate_osc(high, low, close).iloc[-1]
    supertrend = _supertrend_proxy(high, low, close).iloc[-1] if len(close) > 20 else 0
    hull = _hull_ma(close).iloc[-1]
    tema = _tema(close).iloc[-1]
    hull_dev = (close.iloc[-1] - hull) / hull if hull else 0
    tema_dev = (close.iloc[-1] - tema) / tema if tema else 0

    mh = _multi_horizon_trend(close)
    regime = _regime(df)

    weights = {
        "major": {"trend": 0.38, "mom": 0.22, "vol": 0.15, "mean": 0.15, "volume": 0.10},
        "high_vol": {"trend": 0.18, "mom": 0.42, "vol": 0.20, "mean": 0.10, "volume": 0.10},
        "meme": {"trend": 0.12, "mom": 0.48, "vol": 0.20, "mean": 0.10, "volume": 0.10},
        "stable": {"trend": 0.12, "mom": 0.12, "vol": 0.10, "mean": 0.46, "volume": 0.20},
        "perp": {"trend": 0.32, "mom": 0.22, "vol": 0.20, "mean": 0.16, "volume": 0.10},
        "defi": {"trend": 0.28, "mom": 0.28, "vol": 0.18, "mean": 0.16, "volume": 0.10},
        "layer2": {"trend": 0.30, "mom": 0.25, "vol": 0.18, "mean": 0.17, "volume": 0.10},
    }.get(asset_class, {"trend": 0.25, "mom": 0.25, "vol": 0.20, "mean": 0.20, "volume": 0.10})

    score = 0.0
    score += weights["trend"] * np.tanh(mh.get("sma_20", 0) * 10 + mh.get("ema_20", 0) * 8 + mh.get("hull_20", 0) * 6 + mh.get("tema_20", 0) * 5 + (adx - 25) / 20 + supertrend * 0.5)
    score += weights["mom"] * np.tanh((rsi - 50) / 20 + macd_h * 5 + ao * 2 + ac * 5 + trix * 10 + (mfi - 50) / 25 + (stoch_rsi - 0.5) * 2 + (ult_osc - 50) / 30)
    score += weights["vol"] * np.tanh((0.02 - atr / close.iloc[-1]) * 20 if close.iloc[-1] else 0)
    score += weights["mean"] * np.tanh((0.5 - bb_b) * 2 - chaikin / 1e6 - vwap_dev * 5 + dpo / close.iloc[-1] * 50 if close.iloc[-1] else 0 - hull_dev * 3 - tema_dev * 2)
    score += weights["volume"] * np.tanh(force / 1e6 + eom * 10 + (mfi - 50) / 30)

    z_ret = (close.pct_change().iloc[-1] - close.pct_change().mean()) / close.pct_change().std() if close.pct_change().std() else 0
    if abs(z_ret) > 2.5 or mass > 27 or abs(ao) > 5 or abs(ac) > 2 or abs(trix) > 1.5 or abs(dpo) > close.iloc[-1] * 0.05 or abs(mfi - 50) > 40 or abs(vwap_dev) > 0.1 or abs(stoch_rsi - 0.5) > 0.4 or abs(ult_osc - 50) > 30 or abs(hull_dev) > 0.05 or abs(tema_dev) > 0.04:
        score *= 0.52

    thresh = 0.15
    if regime == "high_vol":
        thresh = 0.25
    elif regime == "trending":
        thresh = 0.10
    if asset_class in ("high_vol", "meme"):
        thresh += 0.05

    signal = "hold"
    if score > thresh:
        signal = "buy"
    elif score < -thresh:
        signal = "sell"

    reason = f"regime={regime}, score={score:.3f}, adx={adx:.1f}, stoch_rsi={stoch_rsi:.2f}, ult_osc={ult_osc:.1f}, supertrend={supertrend:.0f}, hull_dev={hull_dev:.3f}"

    return [{
        "timestamp": str(df["timestamp"].iloc[-1]),
        "asset_class": asset_class,
        "signal": signal,
        "score": float(score),
        "regime": regime,
        "indicators": {
            "rsi": float(rsi) if not np.isnan(rsi) else 0,
            "macd_hist": float(macd_h) if not np.isnan(macd_h) else 0,
            "bb_percent_b": float(bb_b) if not np.isnan(bb_b) else 0.5,
            "adx": float(adx) if not np.isnan(adx) else 0,
            "ao": float(ao) if not np.isnan(ao) else 0,
            "ac": float(ac) if not np.isnan(ac) else 0,
            "chaikin": float(chaikin) if not np.isnan(chaikin) else 0,
            "eom": float(eom) if not np.isnan(eom) else 0,
            "force": float(force) if not np.isnan(force) else 0,
            "mass": float(mass) if not np.isnan(mass) else 0,
            "trix": float(trix) if not np.isnan(trix) else 0,
            "dpo": float(dpo) if not np.isnan(dpo) else 0,
            "mfi": float(mfi) if not np.isnan(mfi) else 50,
            "vwap_dev": float(vwap_dev) if not np.isnan(vwap_dev) else 0,
            "stoch_rsi": float(stoch_rsi) if not np.isnan(stoch_rsi) else 0.5,
            "ult_osc": float(ult_osc) if not np.isnan(ult_osc) else 50,
            "supertrend": float(supertrend) if not np.isnan(supertrend) else 0,
            "hull_dev": float(hull_dev) if not np.isnan(hull_dev) else 0,
            "tema_dev": float(tema_dev) if not np.isnan(tema_dev) else 0,
        },
        "reason": reason,
        "version": "201-enhanced"
    }]
