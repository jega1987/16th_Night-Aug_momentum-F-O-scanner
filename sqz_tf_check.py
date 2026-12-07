"""Squeeze state per timeframe for given symbols (as of last stored bar). Lines 'TFC '."""
import json, sys
import pandas as pd
from sqlalchemy import text
from database import engine
from candle_store import CandleStore
from indicators import detect_squeeze, squeeze_range
from config import cfg
store = CandleStore.__new__(CandleStore)
for sym in sys.argv[1:]:
    with engine.connect() as c:
        d1 = pd.read_sql(text("SELECT timestamp, open, high, low, close, volume FROM hist_candles WHERE symbol=:s AND timeframe='1d' ORDER BY timestamp"), c, params={"s": sym})
        h5 = pd.read_sql(text("SELECT timestamp, open, high, low, close, volume FROM hist_candles WHERE symbol=:s AND timeframe='5m' AND timestamp > NOW() - INTERVAL '60 days'"), c, params={"s": sym})
        l5 = pd.read_sql(text("SELECT timestamp, open, high, low, close, volume FROM candles WHERE symbol=:s AND timeframe='5m'"), c, params={"s": sym})
    d5 = pd.concat([h5, l5]).assign(timestamp=lambda d: pd.to_datetime(d.timestamp)).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    d5 = d5[(d5.timestamp.dt.time >= pd.Timestamp("09:15").time()) & (d5.timestamp.dt.time < pd.Timestamp("15:30").time())].reset_index(drop=True)
    d5 = d5[d5.timestamp < "2026-12-07 09:45"]
    frames = {"15m": store.resample(d5, "15m"), "30m": store.resample(d5, "30m"), "60m": store.resample(d5, "60m"), "1d": d1.assign(timestamp=pd.to_datetime(d1.timestamp))}
    for tf, q in frames.items():
        q = q.reset_index(drop=True)
        ins, dur, fired = detect_squeeze(q, cfg.BB_LENGTH, cfg.BB_MULT, cfg.KC_LENGTH, cfg.KC_MULT, cfg.MIN_SQUEEZE_BARS)
        last_on = q.timestamp[ins].iloc[-1] if ins.any() else None
        hi, lo = squeeze_range(q, ins, dur, 20)
        print("TFC " + json.dumps({"sym": sym, "tf": tf, "last_bar": q.timestamp.iloc[-1], "on_now": bool(ins.iloc[-1]),
              "bars_now": int(dur.iloc[-1]), "last_squeeze_bar": last_on,
              "last_squeeze_len": int(dur[ins].iloc[-1]) if ins.any() else 0,
              "range": [round(lo, 2), round(hi, 2)], "close": float(q.close.iloc[-1])}, default=str), flush=True)
