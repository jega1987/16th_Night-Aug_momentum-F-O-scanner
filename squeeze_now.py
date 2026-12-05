"""
Which stocks are in a squeeze right now (as of the last stored candle).

    python squeeze_now.py

Universe = symbols in the live candle store (what the scanner scans).
Candles = Dhan cash 5m in hist_candles, plus the live store for the latest bars.
Same detector as the scanner: Bollinger(20,2) inside Keltner(20,1.5) on
completed 15m bars (15 Min scanner) and 1h bars (One Hour track); "in squeeze"
= on at the last bar for at least MIN_SQUEEZE_BARS bars. Lines start "SQZ ".
"""
import json

import pandas as pd
from sqlalchemy import text

from config import cfg
from database import engine
from candle_store import CandleStore
from indicators import detect_squeeze, squeeze_range


def out(o):
    print("SQZ " + json.dumps(o, default=str), flush=True)


def state(q, min_bars):
    if len(q) < 30:
        return None
    ins, dur, _ = detect_squeeze(q, cfg.BB_LENGTH, cfg.BB_MULT, cfg.KC_LENGTH, cfg.KC_MULT, min_bars)
    on = bool(ins.iloc[-1])
    d = int(dur.iloc[-1]) if on else 0
    hi, lo = squeeze_range(q, ins, dur, cfg.SQUEEZE_RANGE_MAX_BARS)
    return on, d, hi, lo


def main():
    store = CandleStore.__new__(CandleStore)
    with engine.connect() as c:
        syms = [r[0] for r in c.execute(text(
            "SELECT DISTINCT symbol FROM candles WHERE timeframe='5m' AND symbol <> '__series__'"))]
        hist = pd.read_sql(text(
            "SELECT symbol, timestamp, open, high, low, close, volume FROM hist_candles "
            "WHERE timeframe='5m' AND timestamp >= NOW() - INTERVAL '45 days'"), c)
        live = pd.read_sql(text(
            "SELECT symbol, timestamp, open, high, low, close, volume FROM candles "
            "WHERE timeframe='5m' AND timestamp >= NOW() - INTERVAL '10 days'"), c)
    for df in (hist, live):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    rows15, rows1h = [], []
    last_bar = None
    for s in sorted(syms):
        h = hist[hist.symbol == s]
        l = live[live.symbol == s]
        d5 = (pd.concat([h, l]).sort_values("timestamp")
                .drop_duplicates("timestamp", keep="last"))
        d5 = d5[(d5.timestamp.dt.time >= pd.Timestamp("09:15").time())
                & (d5.timestamp.dt.time < pd.Timestamp("15:30").time())].reset_index(drop=True)
        if d5.empty:
            continue
        last_bar = max(last_bar, d5.timestamp.iloc[-1]) if last_bar is not None else d5.timestamp.iloc[-1]
        close = float(d5.close.iloc[-1])
        for tf, bucket in (("15m", rows15), ("60m", rows1h)):
            q = store.resample(d5, tf)
            st = state(q, cfg.MIN_SQUEEZE_BARS)
            if not st:
                continue
            on, d, hi, lo = st
            if on:
                bucket.append({"symbol": s, "bars": d, "ready": d >= cfg.MIN_SQUEEZE_BARS,
                               "hi": round(hi, 2), "lo": round(lo, 2), "close": round(close, 2),
                               "to_hi_pct": round((hi / close - 1) * 100, 2),
                               "to_lo_pct": round((lo / close - 1) * 100, 2)})
    out({"universe": len(syms), "last_bar": last_bar,
         "15m_in_squeeze": len(rows15), "15m_ready_6plus": sum(r["ready"] for r in rows15),
         "1h_in_squeeze": len(rows1h), "1h_ready_6plus": sum(r["ready"] for r in rows1h)})
    for r in sorted(rows15, key=lambda r: -r["bars"]):
        out({"tf": "15m", **r})
    for r in sorted(rows1h, key=lambda r: -r["bars"]):
        out({"tf": "1h", **r})


if __name__ == "__main__":
    main()
