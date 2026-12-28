import math
import numpy as np
import pandas as pd


def _indicators(frame):
    d = frame.copy().sort_values("time").reset_index(drop=True)
    close = d["close"]
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50)
    for span in (9, 21, 50):
        d[f"ema{span}"] = close.ewm(span=span, adjust=False).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    d["macd"] = macd
    d["macd_signal"] = macd.ewm(span=9, adjust=False).mean()
    typical = (d["high"] + d["low"] + close) / 3
    vol = d["volume"].clip(lower=0)
    d["vwap"] = (typical * vol).cumsum() / vol.cumsum().replace(0, np.nan)
    d["vol_ratio"] = vol / vol.rolling(20).mean().replace(0, np.nan)
    d["body"] = (d["close"] - d["open"]).abs()
    d["upper_wick"] = d["high"] - d[["open", "close"]].max(axis=1)
    d["lower_wick"] = d[["open", "close"]].min(axis=1) - d["low"]
    d["bull_engulf"] = (
        (d["close"] > d["open"]) & (d["close"].shift(1) < d["open"].shift(1))
        & (d["close"] >= d["open"].shift(1)) & (d["open"] <= d["close"].shift(1))
    )
    d["bear_engulf"] = (
        (d["close"] < d["open"]) & (d["close"].shift(1) > d["open"].shift(1))
        & (d["close"] <= d["open"].shift(1)) & (d["open"] >= d["close"].shift(1))
    )
    d["bull_rejection"] = (d["lower_wick"] > d["body"] * 1.8) & (d["close"] > d["open"])
    d["bear_rejection"] = (d["upper_wick"] > d["body"] * 1.8) & (d["close"] < d["open"])
    return d


def _resample(frame, minutes):
    return (
        frame.set_index("time").sort_index()
        .resample(f"{minutes}min", label="right", closed="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna().reset_index()
    )


def _wilson_interval(wins, n, z=1.96):
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (100 * max(0.0, center - half), 100 * min(1.0, center + half))


def _score_history(frame):
    """
    Mirrors the live seven-point score using only completed candles.
    The live Kalshi floor strike is replaced by the current 15m block's first
    available candle open as a proxy; it is not the official Kalshi strike.
    """
    one = _indicators(frame)
    three = _indicators(_resample(frame, 3))
    five = _indicators(_resample(frame, 5))

    # For every 1m close, select only 3m/5m bars whose right-edge timestamp
    # is <= that 1m timestamp, preventing use of an unfinished higher-timeframe bar.
    t3 = three["time"].astype("int64").to_numpy()
    t5 = five["time"].astype("int64").to_numpy()
    t1 = one["time"].astype("int64").to_numpy()
    idx3 = np.searchsorted(t3, t1, side="right") - 1
    idx5 = np.searchsorted(t5, t1, side="right") - 1

    bulls = np.zeros(len(one), dtype=int)
    bears = np.zeros(len(one), dtype=int)
    eligible = np.zeros(len(one), dtype=bool)
    target = np.full(len(one), np.nan)

    # 15-minute proxy anchor: first candle open in the current UTC 15m bucket.
    times = pd.to_datetime(one["time"], utc=True)
    bucket = times.dt.floor("15min")
    anchor_open = one.assign(_bucket=bucket).groupby("_bucket")["open"].transform("first").to_numpy()

    for i in range(len(one)):
        j3, j5 = idx3[i], idx5[i]
        if i < 55 or j3 < 50 or j5 < 50:
            continue
        a = one.iloc[i]
        b = three.iloc[j3]
        c = five.iloc[j5]
        spot = float(a["close"])
        strike_proxy = float(anchor_open[i])
        delta_bps = (spot - strike_proxy) / strike_proxy * 10000 if strike_proxy else 0

        bull = bear = 0
        if delta_bps > 1:
            bull += 1
        elif delta_bps < -1:
            bear += 1

        if a["ema9"] > a["ema21"] and a["macd"] > a["macd_signal"]:
            bull += 1
        elif a["ema9"] < a["ema21"] and a["macd"] < a["macd_signal"]:
            bear += 1

        if b["ema9"] > b["ema21"]:
            bull += 1
        elif b["ema9"] < b["ema21"]:
            bear += 1

        if c["ema9"] > c["ema21"] and c["close"] > c["ema50"]:
            bull += 1
        elif c["ema9"] < c["ema21"] and c["close"] < c["ema50"]:
            bear += 1

        if 52 <= a["rsi"] <= 70:
            bull += 1
        elif 30 <= a["rsi"] <= 48:
            bear += 1

        if a["close"] > a["vwap"] and a["vol_ratio"] >= 1.05:
            bull += 1
        elif a["close"] < a["vwap"] and a["vol_ratio"] >= 1.05:
            bear += 1

        if bool(a["bull_engulf"] or a["bull_rejection"]):
            bull += 1
        if bool(a["bear_engulf"] or a["bear_rejection"]):
            bear += 1

        bulls[i], bears[i], eligible[i], target[i] = bull, bear, True, strike_proxy

    return one, bulls, bears, eligible, target


def _signals_for_threshold(one, bulls, bears, eligible, target, threshold):
    signals = []
    for i in range(len(one)):
        if not eligible[i]:
            continue
        side = None
        if bulls[i] >= threshold and bulls[i] >= bears[i] + 2:
            side = "YES"
        elif bears[i] >= threshold and bears[i] >= bulls[i] + 2:
            side = "NO"
        if side:
            signals.append({
                "index": i,
                "time": one.iloc[i]["time"].isoformat(),
                "side": side,
                "bull_score": int(bulls[i]),
                "bear_score": int(bears[i]),
                "entry_spot": float(one.iloc[i]["close"]),
                "strike_proxy": float(target[i]) if np.isfinite(target[i]) else np.nan,
            })
    return signals


def _non_overlapping(signals, horizon):
    selected = []
    next_allowed = -1
    for signal in signals:
        if signal["index"] >= next_allowed:
            selected.append(signal)
            next_allowed = signal["index"] + horizon
    return selected


def run_backtest(candles, thresholds=(3, 4, 5, 6), horizons_minutes=(5, 10, 15),
                 holdout_fraction=0.30):
    """
    Live-style 1m/3m/5m score, chronological development/holdout split,
    and non-overlapping outcomes. No historical Kalshi contract P/L.
    """
    frame = candles.copy().sort_values("time").drop_duplicates("time").reset_index(drop=True)
    if len(frame) < 300:
        raise ValueError("At least 300 one-minute candles are required.")
    if not 0.20 <= float(holdout_fraction) <= 0.40:
        raise ValueError("Holdout share must be between 20% and 40%.")

    one, bulls, bears, eligible, target = _score_history(frame)
    split = int(len(one) * (1 - float(holdout_fraction)))
    if split < 150 or len(one) - split < 60:
        raise ValueError("Not enough candles in development or holdout segment.")

    summary_rows, detail_rows, diagnostic_rows = [], [], []
    for threshold in thresholds:
        threshold = int(threshold)
        candidates = _signals_for_threshold(one, bulls, bears, eligible, target, threshold)

        for horizon in horizons_minutes:
            horizon = int(horizon)
            if horizon not in (5, 10, 15):
                raise ValueError("Horizons must be 5, 10, or 15 minutes.")

            for sample, lower, upper in (
                ("DEVELOPMENT", 0, split),
                ("HOLDOUT", split, len(one)),
            ):
                eligible_signals = [
                    s for s in candidates
                    if lower <= s["index"] and s["index"] + horizon < upper
                ]
                selected = _non_overlapping(eligible_signals, horizon)
                outcomes = []
                for signal in selected:
                    future = float(one.iloc[signal["index"] + horizon]["close"])
                    raw_bps = (future - signal["entry_spot"]) / signal["entry_spot"] * 10000
                    adjusted = raw_bps if signal["side"] == "YES" else -raw_bps
                    correct = adjusted > 0
                    outcomes.append((signal["side"], correct, adjusted, raw_bps))
                    detail_rows.append({
                        "sample": sample,
                        "threshold": threshold,
                        "horizon_min": horizon,
                        "signal_time_utc": signal["time"],
                        "signal": signal["side"],
                        "bull_score": signal["bull_score"],
                        "bear_score": signal["bear_score"],
                        "entry_spot": round(signal["entry_spot"], 2),
                        "15m_open_proxy": round(signal["strike_proxy"], 2),
                        "future_spot": round(future, 2),
                        "BTC_move_bps": round(raw_bps, 2),
                        "direction_adjusted_bps": round(adjusted, 2),
                        "direction_correct": bool(correct),
                    })

                n = len(outcomes)
                wins = sum(1 for x in outcomes if x[1])
                low, high = _wilson_interval(wins, n)
                adjusted_values = [x[2] for x in outcomes]
                summary_rows.append({
                    "sample": sample,
                    "threshold": threshold,
                    "horizon_min": horizon,
                    "independent_signals": n,
                    "accuracy_pct": round(100 * wins / n, 1) if n else np.nan,
                    "accuracy_95ci_low": round(low, 1) if n else np.nan,
                    "accuracy_95ci_high": round(high, 1) if n else np.nan,
                    "avg_directional_move_bps": round(float(np.mean(adjusted_values)), 2) if n else np.nan,
                    "median_directional_move_bps": round(float(np.median(adjusted_values)), 2) if n else np.nan,
                    "worst_directional_move_bps": round(float(np.min(adjusted_values)), 2) if n else np.nan,
                    "best_directional_move_bps": round(float(np.max(adjusted_values)), 2) if n else np.nan,
                })

                for side in ("YES", "NO"):
                    side_outcomes = [x for x in outcomes if x[0] == side]
                    side_n = len(side_outcomes)
                    side_wins = sum(1 for x in side_outcomes if x[1])
                    side_low, side_high = _wilson_interval(side_wins, side_n)
                    diagnostic_rows.append({
                        "sample": sample,
                        "threshold": threshold,
                        "horizon_min": horizon,
                        "side": side,
                        "signals": side_n,
                        "accuracy_pct": round(100 * side_wins / side_n, 1) if side_n else np.nan,
                        "accuracy_95ci_low": round(side_low, 1) if side_n else np.nan,
                        "accuracy_95ci_high": round(side_high, 1) if side_n else np.nan,
                        "avg_directional_move_bps": round(
                            float(np.mean([x[2] for x in side_outcomes])), 2
                        ) if side_n else np.nan,
                    })

    return (
        pd.DataFrame(detail_rows),
        pd.DataFrame(summary_rows),
        pd.DataFrame(diagnostic_rows),
    )
