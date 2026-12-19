"""Sweep parity (19 Dec 2026): for every live signal since a date, recompute the
liquidity-sweep check on (a) exchange candles (hist_candles, Dhan) and (b) the
live store (candles) at the signal's judged bar, vs what live recorded.
Lines 'SWP '. Usage: python sweep_parity.py 2026-11-19"""
import json, sys
import pandas as pd
from sqlalchemy import text
from config import cfg
from database import engine
from filters import FilterEngine
p = lambda o: print("SWP " + json.dumps(o, default=str), flush=True)
since = sys.argv[1] if len(sys.argv) > 1 else "2026-11-19"
fe = FilterEngine(cfg)
cand_n, ref_n = max(1, cfg.SWEEP_MAX_BARS), max(2, cfg.SWEEP_LOOKBACK)

def window(c, table, sym, bar_time):
    q = text(f"SELECT timestamp, open, high, low, close, volume FROM {table} WHERE symbol=:s AND "
             "timeframe='5m' AND timestamp <= :t AND timestamp >= :t0 ORDER BY timestamp")
    t = pd.Timestamp(bar_time)
    df = pd.read_sql(q, c, params={"s": sym, "t": t.to_pydatetime(), "t0": (t - pd.Timedelta(days=7)).to_pydatetime()})
    return df.drop_duplicates("timestamp", keep="last").reset_index(drop=True)

def detail(df, direction):
    if len(df) < cand_n + ref_n + 1:
        return {"sweep": None, "bars": len(df)}
    ref, cands = df.iloc[-(cand_n + ref_n):-cand_n], df.iloc[-cand_n:]
    if direction == "LONG":
        level = float(ref["low"].min()); ext = float(cands["low"].min())
    else:
        level = float(ref["high"].max()); ext = float(cands["high"].max())
    return {"sweep": bool(fe._check_sweep(df, direction)), "level": level, "extreme": ext,
            "cands": [[str(r.timestamp)[11:16], r.high, r.low, r.close] for r in cands.itertuples()]}

with engine.connect() as c:
    sigs = c.execute(text("SELECT id, timestamp, symbol, timeframe, direction, asset_class, r_multiple, "
                          "factor_breakdown FROM signals WHERE timestamp >= :s ORDER BY timestamp"),
                     {"s": since}).mappings().all()
    for s in sigs:
        fb = s["factor_breakdown"] or {}
        if isinstance(fb, str):
            fb = json.loads(fb)
        bt = fb.get("bar_time")
        if not bt:
            p({"id": s["id"], "symbol": s["symbol"], "skip": "no bar_time"}); continue
        out = {"id": s["id"], "ts": str(s["timestamp"])[:16], "symbol": s["symbol"], "tf": s["timeframe"],
               "dir": s["direction"], "asset": s["asset_class"], "R": s["r_multiple"], "bar_time": bt,
               "live_sweep": fb.get("sweep"), "live_comp": fb.get("composite")}
        for table, key in (("hist_candles", "ex"), ("candles", "store")):
            try:
                d = detail(window(c, table, s["symbol"], bt), s["direction"])
            except Exception as exc:
                d = {"error": str(exc)[:120]}
            out[key] = d
        p(out)
