"""
TRENT 23 Dec 2026 (user 26 Dec): momentum before the trade, and live-store vs
exchange 5-minute candles around the 09:30 signal. Lines 'TRN '.
"""
import json
import pandas as pd
from sqlalchemy import text
from database import engine

p = lambda o: print("TRN " + json.dumps(o, default=str), flush=True)
SYM = "TRENT"

with engine.connect() as c:
    # ---- momentum: M = P_t / P_(t-k) - 1 on daily closes up to 22 Dec
    for sym in (SYM, "NIFTY 50", "NIFTY CONSUMPTION"):
        d = pd.read_sql(text("SELECT timestamp, close FROM hist_candles WHERE symbol=:s AND timeframe='1d' "
                             "AND timestamp < '2026-12-23' ORDER BY timestamp"), c, params={"s": sym})
        d = d.drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        if d.empty:
            p({"mom": sym, "error": "no daily data"})
            continue
        last = float(d["close"].iloc[-1])
        row = {"mom": sym, "last_date": str(d["timestamp"].iloc[-1])[:10], "close": last, "days": len(d)}
        for k in (5, 10, 20, 60, 120, 250):
            if len(d) > k:
                row[f"M{k}"] = round((last / float(d["close"].iloc[-1 - k]) - 1) * 100, 2)
        hi52 = float(d["close"].iloc[-250:].max())
        row["pct_from_52w_high"] = round((last / hi52 - 1) * 100, 2)
        row["recent_closes"] = [round(float(x), 1) for x in d["close"].iloc[-8:]]
        p(row)

    # ---- 5m candles 22 Dec 14:00 -> 23 Dec 10:30: exchange vs live store
    q = ("SELECT timestamp, open, high, low, close, volume FROM {t} WHERE symbol=:s AND timeframe='5m' "
         "AND timestamp >= '2026-12-22 14:00' AND timestamp <= '2026-12-23 10:30' ORDER BY timestamp")
    ex = pd.read_sql(text(q.format(t="hist_candles")), c, params={"s": SYM}).drop_duplicates("timestamp", keep="last")
    lv = pd.read_sql(text(q.format(t="candles")), c, params={"s": SYM}).drop_duplicates("timestamp", keep="last")
    m = ex.merge(lv, on="timestamp", how="outer", suffixes=("_ex", "_live")).sort_values("timestamp")
    for _, r in m.iterrows():
        o = {"bar": str(r["timestamp"])[:16]}
        for f in ("open", "high", "low", "close", "volume"):
            a, b = r.get(f + "_ex"), r.get(f + "_live")
            o[f] = [None if pd.isna(a) else round(float(a), 2), None if pd.isna(b) else round(float(b), 2)]
        p(o)

    # ---- what the live scanner logged for TRENT that morning
    try:
        cols = [r[0] for r in c.execute(text(
            "SELECT column_name FROM information_schema.columns WHERE table_name='scan_logs'"))]
        tcol = "timestamp" if "timestamp" in cols else ("created_at" if "created_at" in cols else cols[1])
        rows = c.execute(text(f"SELECT * FROM scan_logs WHERE symbol=:s AND {tcol} >= '2026-12-23 09:00' "
                              f"AND {tcol} <= '2026-12-23 10:00' ORDER BY {tcol}"), {"s": SYM}).mappings().all()
        for r in rows[:40]:
            p({"scanlog": {k: (str(v)[:300] if v is not None else None) for k, v in r.items()}})
    except Exception as exc:
        p({"scanlog_error": str(exc)[:200]})
print("TRN DONE", flush=True)
