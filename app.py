import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

from backtest import run_backtest

# BTC 15M Signal Desk V5 — manual paper execution only.
# Public market data only. No Kalshi authentication or order placement.

KALSHI_BASE = "https://external-api.kalshi.com/trade-api/v2"
COINBASE_BASE = "https://api.coinbase.com/api/v3/brokerage/market"
KRAKEN_BASE = "https://api.kraken.com/0/public"
SERIES = "KXBTC15M"

START_BALANCE = 100.0
RISK_FRACTION = 0.02
DAILY_STOP = 6.0
POLL_SECONDS = 10
SIGNAL_HOLD_SECONDS = 60
MIN_SECONDS_LEFT = 60
MAX_SECONDS_LEFT = 13 * 60
MIN_EDGE = 0.06
FEE_RESERVE = 0.02  # Placeholder only; not a live fee calculation.
MAX_SPREAD = 0.07
MAX_DIVERGENCE_BPS = 8
TAKE_PROFIT = 0.10
STOP_LOSS = 0.07

st.set_page_config(
    page_title="BTC 15M Signal Desk V5.2",
    page_icon="₿",
    layout="centered",
    initial_sidebar_state="collapsed",
)
st.markdown("""
<style>
.block-container{max-width:900px;padding-top:1rem;padding-bottom:3rem}
[data-testid="stMetric"]{background:rgba(128,128,128,.08);padding:.65rem;border-radius:12px}
div.stButton>button{width:100%;min-height:2.7rem;border-radius:11px}
</style>
""", unsafe_allow_html=True)


def get_json(url, params=None):
    response = requests.get(
        url,
        params=params,
        timeout=12,
        headers={"User-Agent": "BTC15m-SignalDesk/5.0"},
    )
    response.raise_for_status()
    return response.json()


def parse_dt(value):
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def fetch_market():
    data = get_json(
        f"{KALSHI_BASE}/markets",
        {"series_ticker": SERIES, "status": "open", "limit": 100},
    )
    now = datetime.now(timezone.utc)
    choices = []
    for market in data.get("markets", []):
        close_at = parse_dt(market.get("close_time") or market.get("expiration_time"))
        if close_at and close_at > now:
            choices.append((close_at, market))
    if not choices:
        raise RuntimeError("No open KXBTC15M contract returned by Kalshi.")
    return sorted(choices, key=lambda item: item[0])[0][1]


def fetch_book(ticker):
    data = get_json(f"{KALSHI_BASE}/markets/{ticker}/orderbook")
    orderbook = data.get("orderbook_fp") or data.get("orderbook") or {}
    yes = orderbook.get("yes_dollars") or orderbook.get("yes") or []
    no = orderbook.get("no_dollars") or orderbook.get("no") or []
    if not yes or not no:
        raise RuntimeError("Kalshi order book is empty.")

    yes_bid = max(float(item[0]) for item in yes)
    no_bid = max(float(item[0]) for item in no)
    yes_ask = 1.0 - no_bid
    no_ask = 1.0 - yes_bid

    return {
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "no_bid": no_bid,
        "no_ask": no_ask,
        "yes_spread": yes_ask - yes_bid,
        "no_spread": no_ask - no_bid,
    }


def fetch_coinbase():
    end = datetime.now(timezone.utc)
    start = end - timedelta(minutes=350)
    params = {
        "start": str(int(start.timestamp())),
        "end": str(int(end.timestamp())),
        "granularity": "ONE_MINUTE",
        "limit": 350,
    }
    data = get_json(f"{COINBASE_BASE}/products/BTC-USD/candles", params)
    rows = data.get("candles", [])
    if len(rows) < 60:
        raise RuntimeError("Coinbase returned too few candles.")

    frame = pd.DataFrame(rows)
    frame["time"] = pd.to_datetime(frame["start"].astype(int), unit="s", utc=True)
    for column in ["low", "high", "open", "close", "volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return (
        frame[["time", "open", "high", "low", "close", "volume"]]
        .dropna()
        .sort_values("time")
        .drop_duplicates("time")
        .reset_index(drop=True)
    )


@st.cache_data(ttl=3600)
def fetch_historical_coinbase(total_candles):
    """Fetch up to 5,000 one-minute candles using bounded API windows."""
    total_candles = int(total_candles)
    if not 100 <= total_candles <= 5000:
        raise ValueError("Choose between 100 and 5,000 candles.")
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    frames = []
    remaining = total_candles
    while remaining > 0:
        count = min(300, remaining)
        start = end - timedelta(minutes=count)
        params = {"start": str(int(start.timestamp())), "end": str(int(end.timestamp())),
                  "granularity": "ONE_MINUTE", "limit": 350}
        payload = get_json(f"{COINBASE_BASE}/products/BTC-USD/candles", params)
        rows = payload.get("candles", [])
        if not rows:
            break
        frame = pd.DataFrame(rows)
        frame["time"] = pd.to_datetime(frame["start"].astype(int), unit="s", utc=True)
        for col in ["low", "high", "open", "close", "volume"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frames.append(frame[["time", "open", "high", "low", "close", "volume"]].dropna())
        remaining -= count
        end = start
    if not frames:
        raise RuntimeError("Coinbase returned no historical candles.")
    combined = (pd.concat(frames, ignore_index=True).drop_duplicates("time")
                .sort_values("time").reset_index(drop=True))
    if len(combined) < 100:
        raise RuntimeError(f"Only {len(combined)} historical candles were returned.")
    return combined.tail(total_candles).reset_index(drop=True)


def fetch_kraken():
    data = get_json(f"{KRAKEN_BASE}/OHLC", {"pair": "XBTUSD", "interval": 1})
    if data.get("error"):
        raise RuntimeError("Kraken: " + ", ".join(data["error"]))

    result = data["result"]
    key = next(item for item in result if item != "last")
    frame = pd.DataFrame(
        result[key],
        columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"],
    )
    frame["time"] = pd.to_datetime(frame["time"].astype(int), unit="s", utc=True)
    for column in ["open", "high", "low", "close", "volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return (
        frame[["time", "open", "high", "low", "close", "volume"]]
        .dropna()
        .sort_values("time")
        .reset_index(drop=True)
    )


def indicators(frame):
    data = frame.copy().sort_values("time").reset_index(drop=True)
    close = data.close
    delta = close.diff()

    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    data["rsi"] = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50)

    for span in [9, 21, 50]:
        data[f"ema{span}"] = close.ewm(span=span, adjust=False).mean()

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    data["macd"] = macd
    data["macd_signal"] = macd.ewm(span=9, adjust=False).mean()

    typical = (data.high + data.low + close) / 3
    volume = data.volume.clip(lower=0)
    data["vwap"] = (typical * volume).cumsum() / volume.cumsum().replace(0, np.nan)
    data["vol_ratio"] = volume / volume.rolling(20).mean().replace(0, np.nan)

    data["body"] = (data.close - data.open).abs()
    data["upper_wick"] = data.high - data[["open", "close"]].max(axis=1)
    data["lower_wick"] = data[["open", "close"]].min(axis=1) - data.low

    data["bull_engulf"] = (
        (data.close > data.open)
        & (data.close.shift(1) < data.open.shift(1))
        & (data.close >= data.open.shift(1))
        & (data.open <= data.close.shift(1))
    )
    data["bear_engulf"] = (
        (data.close < data.open)
        & (data.close.shift(1) > data.open.shift(1))
        & (data.close <= data.open.shift(1))
        & (data.open >= data.close.shift(1))
    )
    data["bull_rejection"] = (data.lower_wick > data.body * 1.8) & (data.close > data.open)
    data["bear_rejection"] = (data.upper_wick > data.body * 1.8) & (data.close < data.open)
    return data


def resample(frame, minutes):
    return (
        frame.set_index("time")
        .sort_index()
        .resample(f"{minutes}min", label="right", closed="right")
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        .dropna()
        .reset_index()
    )


def evaluate(market, book, cb, kr):
    close_at = parse_dt(market.get("close_time") or market.get("expiration_time"))
    open_at = parse_dt(market.get("open_time"))
    if close_at is None:
        raise RuntimeError("Market close time is missing.")

    now = datetime.now(timezone.utc)
    seconds_left = (close_at - now).total_seconds()
    elapsed = (now - open_at).total_seconds() if open_at else None

    target = market.get("floor_strike")
    if target in (None, ""):
        raise RuntimeError("Kalshi floor_strike target is unavailable.")
    target = float(target)

    cb_last, kr_last = cb.iloc[-2], kr.iloc[-2]
    coinbase_price = float(cb_last.close)
    kraken_price = float(kr_last.close)
    spot = (coinbase_price + kraken_price) / 2
    divergence = abs(coinbase_price - kraken_price) / spot * 10000 if spot else 999

    one_min = indicators(cb)
    three_min = indicators(resample(cb, 3))
    five_min = indicators(resample(cb, 5))
    if min(len(three_min), len(five_min)) < 55:
        raise RuntimeError("Not enough completed 3m/5m candles.")

    a, b, c = one_min.iloc[-2], three_min.iloc[-2], five_min.iloc[-2]
    bull = 0
    bear = 0
    evidence = []

    delta_bps = (spot - target) / target * 10000
    if delta_bps > 1:
        bull += 1
        evidence.append("Spot above opening target")
    elif delta_bps < -1:
        bear += 1
        evidence.append("Spot below opening target")

    if a.ema9 > a.ema21 and a.macd > a.macd_signal:
        bull += 1
        evidence.append("1m EMA/MACD bullish")
    elif a.ema9 < a.ema21 and a.macd < a.macd_signal:
        bear += 1
        evidence.append("1m EMA/MACD bearish")

    if b.ema9 > b.ema21:
        bull += 1
        evidence.append("3m trend bullish")
    elif b.ema9 < b.ema21:
        bear += 1
        evidence.append("3m trend bearish")

    if c.ema9 > c.ema21 and c.close > c.ema50:
        bull += 1
        evidence.append("5m trend bullish")
    elif c.ema9 < c.ema21 and c.close < c.ema50:
        bear += 1
        evidence.append("5m trend bearish")

    if 52 <= a.rsi <= 70:
        bull += 1
        evidence.append("1m RSI bullish")
    elif 30 <= a.rsi <= 48:
        bear += 1
        evidence.append("1m RSI bearish")

    if a.close > a.vwap and a.vol_ratio >= 1.05:
        bull += 1
        evidence.append("Above VWAP with volume")
    elif a.close < a.vwap and a.vol_ratio >= 1.05:
        bear += 1
        evidence.append("Below VWAP with volume")

    if bool(a.bull_engulf or a.bull_rejection):
        bull += 1
        evidence.append("Bullish candle pattern")
    if bool(a.bear_engulf or a.bear_rejection):
        bear += 1
        evidence.append("Bearish candle pattern")

    fair_yes = min(0.90, max(0.10, 0.50 + (bull - bear) * 0.055))
    fair_no = 1 - fair_yes
    yes_edge = fair_yes - book["yes_ask"] - FEE_RESERVE
    no_edge = fair_no - book["no_ask"] - FEE_RESERVE

    action, side, entry = "WAIT", None, None
    reason = "Not enough agreement across completed candles."

    if seconds_left < MIN_SECONDS_LEFT:
        reason = "Too close to settlement."
    elif seconds_left > MAX_SECONDS_LEFT:
        reason = "Too early in the contract window."
    elif elapsed is not None and elapsed < 60:
        reason = "Wait for the opening minute to complete."
    elif divergence > MAX_DIVERGENCE_BPS:
        reason = "Coinbase/Kraken divergence is too large."
    elif max(book["yes_spread"], book["no_spread"]) > MAX_SPREAD:
        reason = "Kalshi spread is too wide."
    elif bull >= 5 and bull >= bear + 2 and yes_edge >= MIN_EDGE:
        action, side, entry = "BUY YES", "YES", book["yes_ask"]
        reason = "Bullish setup and heuristic edge filter passed."
    elif bear >= 5 and bear >= bull + 2 and no_edge >= MIN_EDGE:
        action, side, entry = "BUY NO", "NO", book["no_ask"]
        reason = "Bearish setup and heuristic edge filter passed."
    elif bull >= 5 or bear >= 5:
        reason = "Directional setup exists, but modeled price edge is insufficient."

    return {
        "action": action,
        "side": side,
        "entry": entry,
        "reason": reason,
        "bull": bull,
        "bear": bear,
        "fair_yes": fair_yes,
        "fair_no": fair_no,
        "yes_edge": yes_edge,
        "no_edge": no_edge,
        "spot": spot,
        "cb": coinbase_price,
        "kr": kraken_price,
        "divergence": divergence,
        "target": target,
        "delta_bps": delta_bps,
        "rsi": float(a.rsi),
        "seconds_left": seconds_left,
        "evidence": evidence,
        "candle_time": str(a.time),
        "close_at": close_at.isoformat(),
    }


def init_state():
    defaults = {
        "balance": START_BALANCE,
        "daily_pnl": 0.0,
        "day": datetime.now().date().isoformat(),
        "position": None,
        "trades": [],
        "markets": {},
        "current_ticker": None,
        "last_sig_key": None,
        "last_error": None,
        "active_signal": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    today = datetime.now().date().isoformat()
    if st.session_state.day != today:
        st.session_state.day = today
        st.session_state.daily_pnl = 0.0


def preserve_signal(ticker, sig, book):
    """Keep a qualified signal visible briefly across refreshes of the same candle."""
    now = time.time()
    active = st.session_state.active_signal

    if sig["action"] in ("BUY YES", "BUY NO"):
        st.session_state.active_signal = {
            "ticker": ticker,
            "side": sig["side"],
            "candle_time": sig["candle_time"],
            "expires_at": now + SIGNAL_HOLD_SECONDS,
        }
        return sig

    if not active:
        return sig

    same_market = active["ticker"] == ticker
    same_candle = active["candle_time"] == sig["candle_time"]
    not_expired = now < active["expires_at"]

    if not (same_market and same_candle and not_expired):
        st.session_state.active_signal = None
        return sig

    side = active["side"]
    edge = sig["yes_edge"] if side == "YES" else sig["no_edge"]
    ask = book["yes_ask"] if side == "YES" else book["no_ask"]

    # Keep the recommendation only if the market-quality gates still pass
    # and the estimated edge remains above the configured minimum.
    if sig["reason"] == "Not enough agreement across completed candles." and edge >= MIN_EDGE:
        sig["action"] = f"BUY {side}"
        sig["side"] = side
        sig["entry"] = ask
        sig["reason"] = (
            f"Previously qualified {side} signal retained; "
            f"hold expires within {SIGNAL_HOLD_SECONDS} seconds."
        )
        return sig

    st.session_state.active_signal = None
    return sig


def record_market_signal(ticker, sig):
    record = st.session_state.markets.setdefault(
        ticker,
        {
            "ticker": ticker,
            "first_seen": datetime.now().isoformat(timespec="seconds"),
            "latest_signal": "WAIT",
            "latest_reason": "",
            "max_bull": 0,
            "max_bear": 0,
            "recommended_side": None,
            "final_outcome": None,
            "settled": False,
        },
    )
    record["latest_signal"] = sig["action"]
    record["latest_reason"] = sig["reason"]
    record["max_bull"] = max(record["max_bull"], sig["bull"])
    record["max_bear"] = max(record["max_bear"], sig["bear"])

    if sig["action"] in ("BUY YES", "BUY NO"):
        record["recommended_side"] = sig["side"]

    key = (ticker, sig["action"], sig["candle_time"])
    if key != st.session_state.last_sig_key:
        record.setdefault("signal_log", []).append(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "signal": sig["action"],
                "bull": sig["bull"],
                "bear": sig["bear"],
                "yes_edge": round(sig["yes_edge"], 4),
                "no_edge": round(sig["no_edge"], 4),
                "reason": sig["reason"],
            }
        )
        st.session_state.last_sig_key = key


def close_position(exit_price, reason):
    position = st.session_state.position
    if not position:
        return

    pnl = (exit_price - position["entry"]) * position["contracts"]
    st.session_state.balance += pnl
    st.session_state.daily_pnl += pnl
    st.session_state.trades.append(
        {
            "time": datetime.now().isoformat(timespec="seconds"),
            "ticker": position["ticker"],
            "side": position["side"],
            "contracts": position["contracts"],
            "entry": position["entry"],
            "exit": round(exit_price, 4),
            "pnl": round(pnl, 4),
            "reason": reason,
        }
    )
    st.session_state.position = None


def export_rows():
    rows = []
    for ticker, record in st.session_state.markets.items():
        rows.append({key: value for key, value in record.items() if key != "signal_log"})
    return rows


init_state()

st.title("₿ BTC 15M Signal Desk V5")
st.caption("Version 5.2 · Manual paper execution · Public market data · No live orders")

with st.expander("Strategy and limitations"):
    st.write(f"Starting paper balance: ${START_BALANCE:.2f}")
    st.write("Suggested risk budget: 2% of current paper balance per paper entry.")
    st.write("Daily paper loss stop: $6 realized.")
    st.write("Signals use completed 1m/3m/5m candles from Coinbase and Kraken.")
    st.write("A qualified signal can remain visible for up to 60 seconds on the same candle if its edge remains sufficient.")
    st.write("The fair-value estimate is a heuristic score mapping, not a calibrated probability.")
    st.write("The 2¢ fee reserve is a placeholder, not a current Kalshi fee calculation.")
    st.write("This app does not authenticate to Kalshi, submit orders, or guarantee background monitoring.")
    st.write("Session records can reset when Streamlit restarts. Download the CSV exports regularly.")


@st.fragment(run_every=f"{POLL_SECONDS}s")
def dashboard():
    try:
        market = fetch_market()
        ticker = market["ticker"]
        book = fetch_book(ticker)
        cb, kr = fetch_coinbase(), fetch_kraken()

        sig = evaluate(market, book, cb, kr)
        sig = preserve_signal(ticker, sig, book)
        record_market_signal(ticker, sig)
        st.session_state.current_ticker = ticker

        seconds_left = max(0, int(sig["seconds_left"]))
        minutes, seconds = divmod(seconds_left, 60)

        st.subheader(f"{ticker} · {minutes:02d}:{seconds:02d} remaining")
        col1, col2 = st.columns(2)
        col1.metric("Paper balance", f"${st.session_state.balance:.2f}")
        col2.metric("Today's realized P/L", f"${st.session_state.daily_pnl:+.2f}")

        if sig["action"] == "BUY YES":
            st.success("BUY YES — RECOMMENDATION ONLY")
        elif sig["action"] == "BUY NO":
            st.error("BUY NO — RECOMMENDATION ONLY")
        else:
            st.warning("WAIT — NO ENTRY RECOMMENDED")

        st.write("**Reason:** " + sig["reason"])

        col1, col2 = st.columns(2)
        col1.metric("BTC consensus proxy", f"${sig['spot']:,.2f}")
        col2.metric("Kalshi opening target", f"${sig['target']:,.2f}")

        col1, col2 = st.columns(2)
        col1.metric("Bullish score", f"{sig['bull']}/7")
        col2.metric("Bearish score", f"{sig['bear']}/7")

        col1, col2 = st.columns(2)
        col1.metric("YES bid / ask", f"{book['yes_bid']:.2f} / {book['yes_ask']:.2f}")
        col2.metric("NO bid / ask", f"{book['no_bid']:.2f} / {book['no_ask']:.2f}")

        col1, col2 = st.columns(2)
        col1.metric("Estimated YES edge", f"{sig['yes_edge'] * 100:+.1f}¢")
        col2.metric("Estimated NO edge", f"{sig['no_edge'] * 100:+.1f}¢")

        st.caption("Edges are heuristic and include a placeholder fee reserve; they are not proven profitability.")

        if sig["evidence"]:
            with st.expander("Signal evidence"):
                for item in sig["evidence"]:
                    st.write("• " + item)

        position = st.session_state.position
        st.markdown("### Manual paper execution")

        if position:
            bid = book["yes_bid"] if position["side"] == "YES" else book["no_bid"]
            unrealized = (bid - position["entry"]) * position["contracts"]
            col1, col2 = st.columns(2)
            col1.metric(
                f"Open {position['side']} · {position['contracts']} contracts",
                f"${position['cost']:.2f} cost",
            )
            col2.metric("Estimated unrealized P/L", f"${unrealized:+.2f}")
            st.caption(
                f"Entry ${position['entry']:.2f} · suggested take-profit "
                f"${position['take_profit']:.2f} · suggested stop ${position['stop']:.2f}"
            )

            if bid >= position["take_profit"]:
                st.info("Take-profit level reached. Review whether to exit.")
            elif bid <= position["stop"]:
                st.warning("Stop level reached. Review whether to exit.")

            if st.button("SELL / EXIT PAPER POSITION", key=f"exit_{ticker}"):
                close_position(bid, "Manual exit")
                st.rerun()

        else:
            if sig["action"] in ("BUY YES", "BUY NO") and st.session_state.daily_pnl > -DAILY_STOP:
                side = sig["side"]
                entry = sig["entry"]
                budget = st.session_state.balance * RISK_FRACTION
                quantity = int(budget // entry) if entry and entry > 0 else 0

                if quantity > 0:
                    st.write(
                        f"Suggested paper entry: **{side} at ${entry:.2f}** · "
                        f"{quantity} contracts · max cost ${quantity * entry:.2f}"
                    )
                    if st.button(f"CONFIRM PAPER BUY {side}", key=f"buy_{ticker}_{side}"):
                        st.session_state.position = {
                            "ticker": ticker,
                            "side": side,
                            "entry": entry,
                            "contracts": quantity,
                            "cost": quantity * entry,
                            "take_profit": min(0.99, entry + TAKE_PROFIT),
                            "stop": max(0.01, entry - STOP_LOSS),
                        }
                        st.rerun()
                else:
                    st.info("Paper balance is too small for one contract at the current ask.")

            elif st.session_state.daily_pnl <= -DAILY_STOP:
                st.error("Daily paper loss limit reached. New entries disabled.")
            else:
                st.info("No paper entry is suggested. Wait for a qualifying setup.")

        st.markdown("### Market record")
        record = st.session_state.markets[ticker]
        st.write(
            f"Latest: **{record['latest_signal']}** · strongest scores: "
            f"bullish {record['max_bull']}/7, bearish {record['max_bear']}/7"
        )
        st.caption(
            "A market is not marked correct/incorrect until its official outcome is available. "
            "This version does not infer settlement from spot prices."
        )

        st.markdown("### Recent paper trades")
        if st.session_state.trades:
            st.dataframe(
                pd.DataFrame(st.session_state.trades[::-1]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.write("No paper trades recorded yet.")

        st.caption(
            f"Updated {datetime.now().strftime('%H:%M:%S')} · "
            f"refreshes every {POLL_SECONDS}s while this page is open."
        )

    except requests.RequestException as error:
        st.error(f"Market data connection issue: {error}")
    except Exception as error:
        st.warning(f"Waiting for valid market data: {error}")


def backtest_page():
    st.subheader("V5.2 multi-timeframe walk-forward research")
    st.warning(
        "The backtest mirrors the live 1m/3m/5m score rules. Historical Kalshi floor strikes "
        "are unavailable here, so the 15-minute candle-open price is used as a clearly labelled "
        "proxy. This is BTC spot-direction research, not a Kalshi contract P/L backtest."
    )
    count = st.select_slider(
        "Historical 1-minute candles",
        options=[1000, 2000, 3000, 4000, 5000],
        value=3000,
    )
    horizons = st.multiselect("Prediction horizons", [5, 10, 15], default=[5, 10, 15])
    holdout = st.slider("Unseen holdout share (%)", min_value=20, max_value=40, value=30, step=5)
    if st.button("RUN V5.2 WALK-FORWARD BACKTEST", type="primary", disabled=not horizons):
        with st.spinner(f"Downloading up to {count:,} candles and evaluating the live-style strategy..."):
            try:
                history = fetch_historical_coinbase(count)
                details, summary, diagnostics = run_backtest(
                    history,
                    thresholds=[3, 4, 5, 6],
                    horizons_minutes=horizons,
                    holdout_fraction=holdout / 100.0,
                )
                st.session_state["v52_details"] = details
                st.session_state["v52_summary"] = summary
                st.session_state["v52_diagnostics"] = diagnostics
                st.session_state["v52_count"] = len(history)
                st.session_state["v52_holdout"] = holdout
            except Exception as exc:
                st.error(f"Backtest could not run: {exc}")

    if "v52_summary" not in st.session_state:
        st.info("Run the backtest to compare development and unseen holdout performance.")
        return

    summary = st.session_state["v52_summary"]
    details = st.session_state["v52_details"]
    diagnostics = st.session_state["v52_diagnostics"]
    st.caption(
        f"Candles returned: {st.session_state['v52_count']:,}. "
        f"Chronological holdout: last {st.session_state['v52_holdout']}% of data. "
        "Outcome windows do not overlap within each threshold, horizon, and data split."
    )
    st.markdown("### Out-of-sample holdout results")
    holdout_rows = summary[summary["sample"] == "HOLDOUT"].copy()
    if holdout_rows.empty:
        st.warning("Not enough holdout signals to report. Increase the candle count or lower the threshold.")
    else:
        st.dataframe(holdout_rows, use_container_width=True, hide_index=True)
        st.markdown("### Holdout accuracy by threshold and horizon")
        st.line_chart(
            holdout_rows.pivot(index="threshold", columns="horizon_min", values="accuracy_pct")
        )
        st.markdown("### Holdout direction-adjusted movement (bps)")
        st.line_chart(
            holdout_rows.pivot(
                index="threshold", columns="horizon_min", values="avg_directional_move_bps"
            )
        )

    st.markdown("### YES / NO breakdown")
    side_rows = diagnostics[diagnostics["sample"] == "HOLDOUT"].copy()
    if not side_rows.empty:
        st.dataframe(side_rows, use_container_width=True, hide_index=True)

    st.markdown("### Development sample (not the final score)")
    dev_rows = summary[summary["sample"] == "DEVELOPMENT"].copy()
    if not dev_rows.empty:
        st.dataframe(dev_rows, use_container_width=True, hide_index=True)

    st.caption(
        "Accuracy is the share of predictions whose BTC price moved in the predicted direction. "
        "Wilson intervals show sampling uncertainty. A 60% target is not guaranteed; do not "
        "select a setting based only on the development sample."
    )
    st.markdown("### Individual non-overlapping signals")
    st.dataframe(details, use_container_width=True, hide_index=True)
    if not details.empty:
        st.download_button(
            "Download V5.2 backtest CSV",
            details.to_csv(index=False).encode(),
            "btc15m_v52_backtest.csv",
            "text/csv",
        )


init_state()
st.title("₿ BTC 15M Signal Desk V5.2")
st.caption("V5.2 · Manual paper execution · Public market data · No live orders")
mode = st.radio("Workspace", ["Live signal desk", "Backtesting"], horizontal=True, label_visibility="collapsed")
if mode == "Live signal desk":
    dashboard()
else:
    backtest_page()

st.markdown("---")
st.markdown("### Export your records")

if st.session_state.trades:
    st.download_button(
        "Download paper trades CSV",
        pd.DataFrame(st.session_state.trades).to_csv(index=False).encode(),
        "btc15m_v52_paper_trades.csv",
        "text/csv",
    )

if st.session_state.markets:
    st.download_button(
        "Download market signal log CSV",
        pd.DataFrame(export_rows()).to_csv(index=False).encode(),
        "btc15m_v52_market_records.csv",
        "text/csv",
    )

st.caption(
    "Experimental research tool only. Manual buttons update local paper records; they do not place "
    "Kalshi orders. No persistent database is configured, so session data may reset on restart. "
    "Coinbase/Kraken spot feeds are not the CF Benchmarks BRTI settlement index. "
    "Validate extensively before considering real money."
)
st.link_button("Open Kalshi", "https://kalshi.com/markets")
