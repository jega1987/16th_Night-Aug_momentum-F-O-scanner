"""Dump BB / KC / squeeze per bar for one symbol and timeframe. Lines 'SQD '."""
import json, sys
import pandas as pd
from sqlalchemy import text
from database import engine
from candle_store import CandleStore
from indicators import bbands, keltner, detect_squeeze
sym, tf, a, b = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
store = CandleStore.__new__(CandleStore)
with engine.connect() as c:
    h = pd.read_sql(text("SELECT timestamp, open, high, low, close, volume FROM hist_candles WHERE symbol=:s AND timeframe='5m' AND timestamp > NOW() - INTERVAL '60 days'"), c, params={"s": sym})
    l = pd.read_sql(text("SELECT timestamp, open, high, low, close, volume FROM candles WHERE symbol=:s AND timeframe='5m'"), c, params={"s": sym})
for src, d5 in (("dhan", h), ("live+dhan", pd.concat([h, l]))):
    d5 = d5.assign(timestamp=pd.to_datetime(d5.timestamp)).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    d5 = d5[(d5.timestamp.dt.time >= pd.Timestamp("09:15").time()) & (d5.timestamp.dt.time < pd.Timestamp("15:30").time())].reset_index(drop=True)
    q = store.resample(d5, tf).reset_index(drop=True)
    bu, bm, bl = bbands(q["close"], 20, 2.0)
    ku, km, kl = keltner(q, 20, 1.5)
    ins, dur, fired = detect_squeeze(q, 20, 2.0, 20, 1.5, 6)
    m = (q.timestamp >= a) & (q.timestamp <= b)
    for i in q.index[m]:
        print("SQD " + json.dumps({"src": src, "t": str(q.timestamp[i]), "o": q.open[i], "h": q.high[i], "l": q.low[i], "c": q.close[i],
              "bb": [round(bl[i], 1), round(bu[i], 1)], "kc": [round(kl[i], 1), round(ku[i], 1)],
              "bb_w": round(bu[i] - bl[i], 1), "kc_w": round(ku[i] - kl[i], 1), "sqz": bool(ins[i]), "dur": int(dur[i])}), flush=True)
