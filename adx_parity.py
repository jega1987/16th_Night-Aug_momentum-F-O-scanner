"""
ADX parity (user 26 Dec 2026, after TRENT 23 Dec: live ADX 20.21, backtest 16.92).

Part A - every live signal since a date: ADX at its judged bar recomputed on
  (ex)   exchange 5m candles  (hist_candles, what the backtest uses)
  (st)   live candle store    (candles, what the live scanner reads)
both cut like live: session bars only, last SQUEEZE_HISTORY_BARS bars up to
the judged bar. Compared with the ADX live recorded, plus where the two
candle sets differ (missing bars, high/low/close gaps) in the last 150 bars.

Part B - backtest trades (latest run of a label) with no live signal on the
same symbol/day/direction: the live store's ADX at that bar and what the live
scan log said near that time.

Lines 'ADX '. Usage: python adx_parity.py 2026-11-01 livecheck:1h-live
"""
import json
import sys
from datetime import time as dtime

import pandas as pd
from sqlalchemy import text

from config import cfg
from database import engine
from indicators import adx

p = lambda o: print("ADX " + json.dumps(o, default=str), flush=True)
since = sys.argv[1] if len(sys.argv) > 1 else "2026-11-01"
bt_label = sys.argv[2] if len(sys.argv) > 2 else "livecheck:1h-live"
N = int(cfg.SQUEEZE_HISTORY_BARS or 450)
LOOK = 150


def bars(c, table, sym, t):
    q = text(f"SELECT timestamp, open, high, low, close, volume FROM {table} WHERE symbol=:s AND "
             "timeframe='5m' AND timestamp <= :t AND timestamp >= :t0 ORDER BY timestamp")
    t = pd.Timestamp(t)
    df = pd.read_sql(q, c, params={"s": sym, "t": t.to_pydatetime(),
                                   "t0": (t - pd.Timedelta(days=30)).to_pydatetime()})
    df = df.drop_duplicates("timestamp", keep="last")
    tt = pd.to_datetime(df["timestamp"]).dt.time
    df = df[(tt >= dtime(9, 15)) & (tt <= dtime(15, 25))]
    return df.tail(N).reset_index(drop=True)


def adx_of(df):
    if len(df) < 40:
        return None
    return round(float(adx(df.astype({"high": float, "low": float, "close": float}),
                           cfg.ADX_LENGTH).iloc[-1]), 2)


def diff(ex, st):
    a = ex.tail(LOOK).set_index("timestamp")
    b = st.tail(LOOK).set_index("timestamp")
    only_ex = [str(x)[:16] for x in a.index.difference(b.index)]
    only_st = [str(x)[:16] for x in b.index.difference(a.index)]
    j = a.join(b, how="inner", lsuffix="_ex", rsuffix="_st")
    out = {"only_exchange": len(only_ex), "only_store": len(only_st),
           "only_exchange_first": only_ex[:6], "only_store_first": only_st[:6]}
    big = []
    for ts, r in j.iterrows():
        for f in ("high", "low", "close"):
            x, y = float(r[f + "_ex"]), float(r[f + "_st"])
            if x and abs(x - y) / x > 0.0015:          # > 0.15%
                big.append((str(ts)[:16], f, x, y))
    out["price_diffs"] = len(big)
    out["price_diffs_first"] = big[:6]
    return out


with engine.connect() as c:
    sigs = c.execute(text(
        "SELECT id, timestamp, symbol, timeframe, direction, status, r_multiple, factor_breakdown "
        "FROM signals WHERE timestamp >= :s AND r_multiple IS NOT NULL ORDER BY timestamp"),
        {"s": since}).mappings().all()
    for s in sigs:
        fb = s["factor_breakdown"] or {}
        if isinstance(fb, str):
            try:
                fb = json.loads(fb)
            except Exception:
                fb = {}
        bar_t = fb.get("bar_time") or s["timestamp"]
        sym = s["symbol"]
        thr = cfg.adx_threshold(sym)
        ex, st = bars(c, "hist_candles", sym, bar_t), bars(c, "candles", sym, bar_t)
        a_ex, a_st = adx_of(ex), adx_of(st)
        row = {"part": "A", "id": s["id"], "time": str(s["timestamp"])[:16], "bar": str(bar_t)[:16],
               "sym": sym, "tf": s["timeframe"], "dir": s["direction"], "R": s["r_multiple"],
               "status": s["status"], "thr": thr, "adx_live": fb.get("adx_value"),
               "adx_ex": a_ex, "adx_store": a_st, "n_ex": len(ex), "n_store": len(st),
               "ex_last": str(ex["timestamp"].iloc[-1])[:16] if len(ex) else None,
               "store_last": str(st["timestamp"].iloc[-1])[:16] if len(st) else None}
        if a_ex is not None and fb.get("adx_value") is not None:
            row["live_pass"] = float(fb["adx_value"]) > thr
            row["ex_pass"] = a_ex > thr
        if len(ex) and len(st):
            row["diff"] = diff(ex, st)
        p(row)

    # ---- Part B: backtest trades live never took
    rid = c.execute(text("SELECT run_id FROM backtest_trades WHERE label=:l ORDER BY created_at DESC LIMIT 1"),
                    {"l": bt_label}).scalar()
    if rid:
        bt = pd.read_sql(text("SELECT symbol, direction, signal_bar, entry_time, r, adx FROM backtest_trades "
                              "WHERE label=:l AND run_id=:r AND entry_time >= :s ORDER BY entry_time"),
                         c, params={"l": bt_label, "r": rid, "s": since})
        live = {(s["symbol"], str(s["timestamp"])[:10], s["direction"]) for s in sigs}
        for _, r in bt.iterrows():
            key = (r["symbol"], str(r["entry_time"])[:10], r["direction"])
            if key in live:
                continue
            bar_t = pd.Timestamp(r["signal_bar"])
            st = bars(c, "candles", r["symbol"], bar_t)
            ex = bars(c, "hist_candles", r["symbol"], bar_t)
            logs = c.execute(text(
                "SELECT timestamp, timeframe, passed, rejection_reason, adx_value, composite_score FROM scan_logs "
                "WHERE symbol=:s AND timestamp BETWEEN :a AND :b ORDER BY timestamp"),
                {"s": r["symbol"], "a": (bar_t + pd.Timedelta(minutes=4)).to_pydatetime(),
                 "b": (bar_t + pd.Timedelta(minutes=12)).to_pydatetime()}).mappings().all()
            p({"part": "B", "sym": r["symbol"], "dir": r["direction"], "bar": str(bar_t)[:16],
               "bt_R": round(float(r["r"]), 2), "adx_bt": r["adx"], "adx_ex": adx_of(ex), "adx_store": adx_of(st),
               "thr": cfg.adx_threshold(r["symbol"]),
               "scanlog": [{k: str(v)[:160] for k, v in m.items()} for m in logs][:4],
               "diff": diff(ex, st) if len(ex) and len(st) else None})
    else:
        p({"part": "B", "error": f"no backtest run for {bt_label}"})
print("ADX DONE", flush=True)
