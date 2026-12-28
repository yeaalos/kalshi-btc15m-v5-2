# BTC 15M Signal Desk V5.2

## Files
- `app.py` — Streamlit live signal desk and V5.2 backtesting UI.
- `backtest.py` — live-style multi-timeframe historical scoring engine.
- `requirements.txt` — Python dependencies.

## Deploy
Upload all four files to the root of a new GitHub repository. Deploy on Streamlit Community Cloud with:
- Branch: `main`
- Main file path: `app.py`

## V5.2 research methodology
- Reproduces the live seven-point directional score using completed 1m, 3m and 5m candles.
- Uses only completed higher-timeframe candles at each historical decision point.
- Uses the 15-minute bucket's first 1m open as a proxy for the live Kalshi floor strike, because historical Kalshi strikes are not fetched.
- Splits data chronologically into a development segment and a later unseen holdout segment.
- Reports YES and NO accuracy separately, Wilson 95% intervals, directional movement, and non-overlapping outcome windows.
- Tests BTC spot direction only. It does not model Kalshi historical order books, contract prices, settlement index, fees, spreads, or fills.
- 60% accuracy is a target, not a guarantee. Do not choose settings based only on the development sample.

## Safety
Paper research only. The app does not place live Kalshi orders.
