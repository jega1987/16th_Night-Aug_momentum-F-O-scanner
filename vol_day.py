"""5m candles for one symbol and day(s) with volume vs the previous 20 bars
(the scanner's volume rule) and daily totals vs the 20-day average. Lines 'VOL '."""
import json, sys
import pandas as pd
from sqlalchemy import text
from database import engine
p = lambda o: print("VOL " + json.dumps(o, default=str), flush=True)
sym = sys.argv[1]
days = sys.argv[2].split(",")
with engine.connect() as c:
    df = pd.read_sql(text("SELECT timestamp, open, high, low, close, volume FROM hist_candles "
                          "WHERE symbol=:s AND timeframe='5m' AND timestamp >= NOW() - INTERVAL '70 days' "
                          "ORDER BY timestamp"), c, params={"s": sym})
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["avg20"] = df["volume"].shift(1).rolling(20).mean()
df["ratio"] = df["volume"] / df["avg20"]
df["day"] = df["timestamp"].dt.date.astype(str)
daily = df.groupby("day").agg(vol=("volume", "sum"), o=("open", "first"), c=("close", "last"),
                              lo=("low", "min"), hi=("high", "max"))
daily["avg20d"] = daily["vol"].shift(1).rolling(20).mean()
for d in days:
    if d in daily.index:
        r = daily.loc[d]
        p({"daily": d, "vol": int(r.vol), "avg20d": int(r.avg20d) if r.avg20d == r.avg20d else None,
           "x": round(r.vol / r.avg20d, 2) if r.avg20d else None, "open": r.o, "close": r.c, "low": r.lo, "high": r.hi})
    for _, r in df[df["day"] == d].iterrows():
        p({"t": r.timestamp.strftime("%Y-%m-%d %H:%M"), "o": r.open, "h": r.high, "l": r.low, "c": r.close,
           "v": int(r.volume), "x": round(r.ratio, 2) if r.ratio == r.ratio else None})
