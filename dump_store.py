"""Dump live-store rows (id order = insert order) and Dhan rows for one symbol around a day. Lines 'DMP '."""
import json, sys
import pandas as pd
from sqlalchemy import text
from database import engine
sym = sys.argv[1] if len(sys.argv) > 1 else "KOTAKBANK"
with engine.connect() as c:
    live = pd.read_sql(text("SELECT id, timestamp, open, high, low, close FROM candles WHERE symbol=:s AND timeframe='5m' ORDER BY id"), c, params={"s": sym})
    hist = pd.read_sql(text("SELECT timestamp, open, high, low, close FROM hist_candles WHERE symbol=:s AND timeframe='5m' AND timestamp >= '2026-12-03' ORDER BY timestamp"), c, params={"s": sym})
    other = pd.read_sql(text("SELECT timeframe, COUNT(*) n, MIN(timestamp) a, MAX(timestamp) b, MIN(id) i0, MAX(id) i1 FROM candles WHERE symbol=:s GROUP BY timeframe"), c, params={"s": sym})
p = lambda o: print("DMP " + json.dumps(o, default=str), flush=True)
p({"by_tf": other.to_dict("records")})
# insert batches: runs of consecutive ids
live["gap"] = live["id"].diff().fillna(1) != 1
live["batch"] = live["gap"].cumsum()
for b, g in live.groupby("batch"):
    p({"batch": int(b), "ids": [int(g.id.min()), int(g.id.max())], "n": len(g), "ts": [str(g.timestamp.min()), str(g.timestamp.max())]})
l3 = live[live.timestamp >= "2026-12-03"].set_index("timestamp")
h3 = hist.set_index("timestamp")
for t in sorted(set(l3.index) | set(h3.index)):
    if t > pd.Timestamp("2026-12-04 10:15"):
        break
    a = h3.loc[t] if t in h3.index else None
    b = l3.loc[t] if t in l3.index else None
    p({"t": str(t), "dhan_hl": None if a is None else [a.high, a.low], "live_hl": None if b is None else [b.high, b.low], "live_id": None if b is None else int(b.id)})
