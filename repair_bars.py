"""
Overwrite today's stored 5m candles with Kite's own closed bars (one-off repair).

    python repair_bars.py [--since 09:15] [--dry]

8 Dec 2026: the 09:15 bar of every symbol was stored as a one-minute REST
snapshot. This refetches today's 5m candles per symbol and upserts every bar
that has fully closed. Lines start "RPR ".
"""
import argparse
import json
import time as _time
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import text

from clock import now_naive
from database import engine


def out(o):
    print("RPR " + json.dumps(o, default=str), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="09:15")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--day", default="", help="YYYY-MM-DD (default today)")
    a = ap.parse_args()
    from kiteconnect import KiteConnect
    from config import cfg
    from feed_kite import KiteFeed
    token = KiteFeed.load_token()
    if not token:
        out({"error": "no Kite token for today"})
        return
    kite = KiteConnect(api_key=cfg.KITE_API_KEY)
    kite.set_access_token(token)
    inst = {r["tradingsymbol"]: r["instrument_token"] for r in kite.instruments("NSE")}
    idx = {"NIFTY 50": 256265, "NIFTY BANK": 260105, "BANKNIFTY": 260105}
    now = now_naive()
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if a.day:
        day = datetime.strptime(a.day, "%Y-%m-%d")
        now = min(now, day.replace(hour=15, minute=30))
    hh, mm = (int(x) for x in a.since.split(":"))
    start = day.replace(hour=hh, minute=mm)
    with engine.connect() as c:
        syms = [r[0] for r in c.execute(text(
            "SELECT DISTINCT symbol FROM candles WHERE timeframe='5m' AND timestamp >= :d AND timestamp < :e"),
            {"d": day, "e": day + timedelta(days=1)})]
    fixed, diffs, missing = 0, [], []
    for s in syms:
        tok = inst.get(s) or idx.get(s)
        if not tok:
            missing.append(s)
            continue
        try:
            rows = kite.historical_data(tok, start, now, "5minute")
        except Exception as exc:
            out({"sym": s, "error": str(exc)[:120]})
            _time.sleep(0.4)
            continue
        _time.sleep(0.35)
        with engine.begin() as c:
            for r in rows:
                ts = pd.Timestamp(r["date"]).tz_localize(None).to_pydatetime()
                if ts + timedelta(minutes=5) > now:
                    continue
                old = c.execute(text("SELECT high, low, close, volume FROM candles WHERE symbol=:s AND "
                                     "timeframe='5m' AND timestamp=:t"), {"s": s, "t": ts}).first()
                vals = {"s": s, "t": ts, "o": r["open"], "h": r["high"], "l": r["low"], "c": r["close"],
                        "v": r["volume"]}
                if old and ts == start and len(diffs) < 15:
                    diffs.append({"sym": s, "old_hlcv": list(old), "kite_hlcv": [r["high"], r["low"], r["close"], r["volume"]]})
                if a.dry:
                    continue
                if old:
                    c.execute(text("UPDATE candles SET open=:o, high=:h, low=:l, close=:c, volume=:v "
                                   "WHERE symbol=:s AND timeframe='5m' AND timestamp=:t"), vals)
                else:
                    c.execute(text("INSERT INTO candles (symbol, timeframe, timestamp, open, high, low, close, volume) "
                                   "VALUES (:s, '5m', :t, :o, :h, :l, :c, :v)"), vals)
                fixed += 1
    out({"symbols": len(syms), "bars_written": fixed, "dry": a.dry, "missing": missing[:20]})
    for d in diffs:
        out(d)


if __name__ == "__main__":
    main()
