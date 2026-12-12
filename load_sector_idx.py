"""
Load NSE sector index 15m candles from Dhan into hist_candles (for the
sector-trend backtest). Names match sector_trend.INDUSTRY_INDEX / NIFTY BANK.

    python load_sector_idx.py [--days 400]

Lines start "SEC ".
"""
import argparse
import json
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import text

from database import engine


def out(o):
    print("SEC " + json.dumps(o, default=str), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=400)
    a = ap.parse_args()
    import sector_trend
    from dhan_data import DhanData
    names = sorted({"NIFTY BANK"} | {c for v in sector_trend.INDUSTRY_INDEX.values() for c in v})
    dh = DhanData()
    dh.login()
    import requests
    from dhan_data import MASTER_URL
    master = requests.get(MASTER_URL, timeout=180).text
    ids = {}
    for n in names:
        m = dh.instrument_map([n], text=master)
        if n not in m:
            m2 = dh.instrument_map([n.replace(" ", "")], text=master)
            if m2:
                m = {n: list(m2.values())[0]}
        if n in m and m[n][1] == "IDX_I":
            ids[n] = m[n]
    out({"found": sorted(ids), "missing": sorted(set(names) - set(ids))})
    end = datetime.now().replace(hour=23, minute=59, second=0, microsecond=0)
    start0 = end - timedelta(days=a.days)
    total = 0
    for n, (sid, seg, inst) in ids.items():
        rows_n = 0
        s = start0
        while s < end:
            e = min(s + timedelta(days=85), end)
            try:
                df = dh.intraday(sid, seg, inst, s.replace(hour=9, minute=0), e, interval=15)
            except Exception as exc:
                out({"sym": n, "chunk": str(s.date()), "error": str(exc)[:120]})
                s = e
                continue
            s = e
            if df is None or not len(df):
                continue
            df = df.copy()
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            try:
                df["timestamp"] = df["timestamp"].dt.tz_localize(None)
            except TypeError:
                pass
            rows = [{"symbol": n, "timeframe": "15m", "timestamp": r.timestamp.to_pydatetime(),
                     "open": float(r.open), "high": float(r.high), "low": float(r.low),
                     "close": float(r.close), "volume": 0.0, "oi": None, "source": "dhan_spot"}
                    for r in df.itertuples()]
            with engine.begin() as c:
                c.execute(text("INSERT INTO hist_candles (symbol, timeframe, timestamp, open, high, low, "
                               "close, volume, oi, source) VALUES (:symbol, :timeframe, :timestamp, :open, "
                               ":high, :low, :close, :volume, :oi, :source) "
                               "ON CONFLICT (symbol, timeframe, timestamp) DO NOTHING"), rows)
            rows_n += len(rows)
        total += rows_n
        out({"sym": n, "rows": rows_n})
    out({"done": total})


if __name__ == "__main__":
    main()
