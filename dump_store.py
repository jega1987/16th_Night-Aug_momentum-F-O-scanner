"""Session-end bars per day: hist_candles (Dhan) vs candles (live store). Lines 'DMP '."""
import json, sys
import pandas as pd
from sqlalchemy import text
from database import engine
p = lambda o: print("DMP " + json.dumps(o, default=str), flush=True)
sym = sys.argv[1] if len(sys.argv) > 1 else "KOTAKBANK"
q = """SELECT DATE(timestamp) d, COUNT(*) n, MAX(timestamp) last,
       SUM(CASE WHEN timestamp::time >= '15:15' THEN 1 ELSE 0 END) late
       FROM {t} WHERE symbol=:s AND timeframe='5m' AND timestamp >= '2026-11-10' GROUP BY 1 ORDER BY 1"""
with engine.connect() as c:
    for t in ("hist_candles", "candles"):
        for r in c.execute(text(q.format(t=t)), {"s": sym}).mappings():
            p({"table": t, **dict(r)})
    r = c.execute(text("""SELECT COUNT(*) n, SUM(CASE WHEN timestamp::time >= '15:15' THEN 1 ELSE 0 END) late,
                          COUNT(DISTINCT symbol) syms FROM hist_candles WHERE timeframe='5m' AND timestamp >= '2026-06-01'""")).mappings().first()
    p({"hist_all_since_jun": dict(r)})
    r = c.execute(text("""SELECT DATE_TRUNC('month', timestamp) m, SUM(CASE WHEN timestamp::time >= '15:15' THEN 1 ELSE 0 END) late, COUNT(*) n
                          FROM hist_candles WHERE timeframe='5m' AND symbol=:s GROUP BY 1 ORDER BY 1"""), {"s": sym}).mappings().all()
    for x in r:
        p({"hist_month": dict(x)})
