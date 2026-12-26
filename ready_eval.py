"""
Ready-to-break-out list check (user 26 Dec 2026).

The dashboard list = One Hour coils whose price is still inside the box
(scan_logs 1h rows "Close X inside squeeze range LO-HI"). For each symbol and
day since SINCE, the first such row is one list entry. For each entry, on
exchange candles (hist_candles):
  - pre-score like filters.readiness(): nearest side, soft factors (rsi,
    sweep, structure, oi neutral, htf) weighted like live
  - what happened next, to the end of the NEXT session: did a 5-minute close
    break the box, which side, was it the nearest side, did it hold (break-day
    close still outside) and the best move after the break in box widths
  - did a live One Hour signal fire on it
Lines 'RDY ' (one per entry) and 'RDYSUM ' (summary).
"""
import json
import re
import sys
from datetime import time as dtime

import pandas as pd
from sqlalchemy import text

from candle_store import CandleStore
from config import cfg
from database import engine
from filters import FilterEngine
from indicators import rsi

cfg.OI_SCORE_NEUTRAL = True
p = lambda tag, o: print(tag + " " + json.dumps(o, default=str), flush=True)
SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-12-04"
fe = FilterEngine(cfg)
RX = re.compile(r"inside squeeze range ([\d.]+)-([\d.]+)")


def sess(df):
    tt = pd.to_datetime(df["timestamp"]).dt.time
    return df[(tt >= dtime(9, 15)) & (tt <= dtime(15, 25))].reset_index(drop=True)


def pre_score(win, close, hi, lo):
    up, down = hi - close, close - lo
    side = "LONG" if up <= down else "SHORT"
    sc = {}
    r = float(rsi(win["close"].astype(float), cfg.RSI_LENGTH).iloc[-1])
    sc["rsi"] = 1.0 if (r > cfg.RSI_LONG_MIN if side == "LONG" else r < cfg.RSI_SHORT_MAX) else 0.0
    sc["sweep"] = 1.0 if fe._check_sweep(win, side) else 0.0
    sc["structure"] = 1.0 if fe._check_structure(win, side) else 0.0
    sc["oi"] = fe._score_oi(None, side)
    try:
        htf = CandleStore.resample(win, cfg.HTF_TIMEFRAME)
        sc["htf"] = fe._score_htf(htf, side, close)
    except Exception:
        sc["htf"] = 0.0
    w = cfg.FACTOR_WEIGHTS
    soft = {k: v for k, v in w.items() if k not in cfg.HARD_FAIL_FACTORS}
    comp = sum(sc.get(k, 0.0) * v for k, v in soft.items()) / (sum(soft.values()) or 1.0)
    return side, round(comp, 3), sc, round(max(0.0, up if side == "LONG" else down) / close * 100, 2)


with engine.connect() as c:
    logs = pd.read_sql(text(
        "SELECT timestamp, symbol, rejection_reason, close FROM scan_logs WHERE timeframe='1h' "
        "AND timestamp >= :s AND rejection_reason LIKE '%%inside squeeze range%%' ORDER BY timestamp"),
        c, params={"s": SINCE})
    logs["day"] = pd.to_datetime(logs["timestamp"]).dt.date
    first = logs.groupby(["symbol", "day"]).head(1)
    sig = pd.read_sql(text("SELECT symbol, timestamp, direction, r_multiple FROM signals "
                           "WHERE timeframe='1h' AND timestamp >= :s"), c, params={"s": SINCE})
    sig["day"] = pd.to_datetime(sig["timestamp"]).dt.date
    days = sorted(pd.to_datetime(pd.read_sql(text(
        "SELECT DISTINCT date(timestamp) d FROM hist_candles WHERE symbol='NIFTY 50' AND timeframe='5m' "
        "AND timestamp >= :s"), c, params={"s": SINCE})["d"]).dt.date)
    rows = []
    cache = {}
    for _, e in first.iterrows():
        m = RX.search(e["rejection_reason"] or "")
        if not m:
            continue
        lo, hi = float(m.group(1)), float(m.group(2))
        sym, t, day = e["symbol"], pd.Timestamp(e["timestamp"]), e["day"]
        nxt = [d for d in days if d > day]
        end_day = nxt[0] if nxt else day
        if sym not in cache:
            d5 = pd.read_sql(text("SELECT timestamp, open, high, low, close, volume FROM hist_candles "
                                  "WHERE symbol=:s AND timeframe='5m' AND timestamp >= :a ORDER BY timestamp"),
                             c, params={"s": sym, "a": (pd.Timestamp(SINCE) - pd.Timedelta(days=30)).to_pydatetime()})
            cache[sym] = sess(d5.drop_duplicates("timestamp", keep="last"))
        d5 = cache[sym]
        if d5.empty:
            continue
        ts = pd.to_datetime(d5["timestamp"])
        # bar judged at log time t = the 5m bar that closed just before t
        past = d5[ts <= t - pd.Timedelta(minutes=5)]
        if len(past) < 60:
            continue
        win = past.tail(450).reset_index(drop=True)
        close = float(win["close"].iloc[-1])
        side, comp, sc, dist = pre_score(win, close, hi, lo)
        fut = d5[(ts > t - pd.Timedelta(minutes=5)) & (ts.dt.date <= end_day)].reset_index(drop=True)
        broke, bside, btime, held, mfe, mae = False, None, None, None, None, None
        width = hi - lo
        for k, b in fut.iterrows():
            cl = float(b["close"])
            if cl > hi or cl < lo:
                broke, bside, btime = True, ("LONG" if cl > hi else "SHORT"), str(b["timestamp"])[:16]
                after = fut.iloc[k:]
                bday = pd.Timestamp(b["timestamp"]).date()
                day_rows = after[pd.to_datetime(after["timestamp"]).dt.date == bday]
                last_close = float(day_rows["close"].iloc[-1])
                held = (last_close > hi) if bside == "LONG" else (last_close < lo)
                if bside == "LONG":
                    mfe = (float(after["high"].max()) - hi) / width
                    mae = (hi - float(day_rows["low"].min())) / width
                else:
                    mfe = (lo - float(after["low"].min())) / width
                    mae = (float(day_rows["high"].max()) - lo) / width
                break
        s_hit = sig[(sig.symbol == sym) & (sig.day >= day) & (sig.day <= end_day)]
        r = {"sym": sym, "day": str(day), "time": str(t)[11:16], "hi": hi, "lo": lo, "close": close,
             "box_pct": round(width / close * 100, 2), "side": side, "score": comp,
             "score_ok": comp >= cfg.EQ_MIN_COMPOSITE, "dist_pct": dist, "factors": sc,
             "broke": broke, "break_side": bside, "break_time": btime,
             "nearest_right": (bside == side) if broke else None, "held": held,
             "mfe_w": None if mfe is None else round(mfe, 2), "mae_w": None if mae is None else round(mae, 2),
             "signal": len(s_hit) > 0,
             "signal_R": None if s_hit.empty else [round(float(x), 2) for x in s_hit["r_multiple"].dropna()]}
        rows.append(r)
        p("RDY", r)

R = pd.DataFrame(rows)
if R.empty:
    p("RDYSUM", {"error": "no entries"})
    sys.exit()


def summ(d, name):
    b = d[d.broke]
    return {"group": name, "entries": len(d), "per_day": round(len(d) / max(1, d["day"].nunique()), 1),
            "broke%": round(d.broke.mean() * 100, 1),
            "nearest_side_right%": round(b.nearest_right.mean() * 100, 1) if len(b) else None,
            "held%": round(b.held.mean() * 100, 1) if len(b) else None,
            "mfe_w_median": round(b.mfe_w.median(), 2) if len(b) else None,
            "moved_1box%": round((b.mfe_w >= 1).mean() * 100, 1) if len(b) else None,
            "signals": int(d.signal.sum())}


p("RDYSUM", summ(R, "all"))
p("RDYSUM", summ(R[R.score_ok], "score_ok"))
p("RDYSUM", summ(R[~R.score_ok], "score_low"))
for lo_, hi_ in ((0, 0.5), (0.5, 0.7), (0.7, 0.75), (0.75, 0.85), (0.85, 1.01)):
    p("RDYSUM", summ(R[(R.score >= lo_) & (R.score < hi_)], f"score {lo_}-{hi_}"))
for lo_, hi_ in ((0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 99)):
    p("RDYSUM", summ(R[(R.dist_pct >= lo_) & (R.dist_pct < hi_)], f"dist {lo_}-{hi_}%"))
print("RDY DONE", flush=True)
