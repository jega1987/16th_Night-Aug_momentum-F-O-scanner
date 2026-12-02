"""
After a stop-loss: did the stock go our way within the next 2 sessions? (2 Dec 2026, user)

    python sl_followup.py [label ...]     default: slstart:15m-live slstart:1h-live

For each stopped-out backtest trade it reads the 5-minute candles from the
stop-out bar to the end of the 2nd session after the exit day and asks:

  reached_T1  price later reached the original T1 (entry + 1.5R in the signal's direction)
  reached_T2  ... the original T2 (entry + 2.5R)
  deeper_1R   before reaching T1, price first went a further 1R beyond the stop
              (so a stop 1R wider would ALSO have been hit)
  saved_by_wider_stop  reached T1 without going a further 0.5R / 1R past the stop
                       (a stop 1.5x / 2x as wide would have survived and paid)

Prints FOLLOW lines (one summary per label + a few examples).
"""
import json
import sys

import pandas as pd
from sqlalchemy import text

from database import engine

STOP_REASONS = ("stop", "gap through stop")


def latest(label):
    with engine.connect() as c:
        rid = c.execute(text("SELECT run_id FROM backtest_trades WHERE label = :l "
                             "ORDER BY created_at DESC LIMIT 1"), {"l": label}).scalar()
        if rid is None:
            return pd.DataFrame()
        return pd.read_sql(text("SELECT * FROM backtest_trades WHERE label = :l AND run_id = :r"),
                           c, params={"l": label, "r": rid})


_bars = {}


def bars(symbol):
    if symbol not in _bars:
        with engine.connect() as c:
            df = pd.read_sql(text("SELECT timestamp, high, low, close FROM hist_candles WHERE "
                                  "symbol = :s AND timeframe = '5m' ORDER BY timestamp"),
                             c, params={"s": symbol})
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["day"] = df["timestamp"].dt.date
        _bars[symbol] = df
    return _bars[symbol]


def follow(t):
    d = bars(t["symbol"])
    ex = pd.Timestamp(t["exit_time"])
    days = sorted(d.loc[d["timestamp"] > ex, "day"].unique())
    if not days:
        return None
    ex_day = ex.date()
    keep = [x for x in days if x == ex_day][:1] + [x for x in days if x > ex_day][:2]
    w = d[(d["timestamp"] > ex) & (d["day"].isin(keep))]
    if not len(w):
        return None
    entry, risk = float(t["entry"]), float(t["risk"])
    long_side = t["direction"] == "LONG"
    sign = 1 if long_side else -1
    stop = entry - sign * risk
    t1, t2 = entry + sign * 1.5 * risk, entry + sign * 2.5 * risk
    worst_before_t1 = 0.0          # how far past the stop (in R) before T1 was touched
    got_t1 = got_t2 = False
    best = -9.0
    for r in w.itertuples():
        fav = (r.high if long_side else r.low)
        adv = (r.low if long_side else r.high)
        past = (stop - adv) / risk if long_side else (adv - stop) / risk
        if not got_t1:
            worst_before_t1 = max(worst_before_t1, past)
        best = max(best, (fav - entry) * sign / risk)
        if (fav >= t1) if long_side else (fav <= t1):
            got_t1 = True
        if (fav >= t2) if long_side else (fav <= t2):
            got_t2 = True
    return {"reached_T1": got_t1, "reached_T2": got_t2, "best_R": round(best, 2),
            "past_stop_before_T1_R": round(worst_before_t1, 2),
            "saved_by_1.5x": got_t1 and worst_before_t1 < 0.5,
            "saved_by_2x": got_t1 and worst_before_t1 < 1.0}


def main(labels):
    for label in labels:
        df = latest(label)
        if not len(df):
            print("FOLLOW " + json.dumps({"label": label, "note": "no trades"}), flush=True)
            continue
        st = df[df["exit_reason"].isin(STOP_REASONS)].copy()
        rows = []
        for t in st.to_dict("records"):
            f = follow(t)
            if f:
                rows.append(dict(f, symbol=t["symbol"], entry_time=str(t["entry_time"]),
                                 direction=t["direction"]))
        f = pd.DataFrame(rows)
        n = len(f)
        if not n:
            continue
        pct = lambda col: round(float(f[col].mean() * 100), 1)
        print("FOLLOW " + json.dumps({
            "label": label, "trades": len(df), "stopped": len(st), "checked": n,
            "reached_T1_within_2d%": pct("reached_T1"), "reached_T2_within_2d%": pct("reached_T2"),
            "saved_by_1.5x_stop%": pct("saved_by_1.5x"), "saved_by_2x_stop%": pct("saved_by_2x"),
            "median_best_R_after": round(float(f["best_R"].median()), 2),
            "median_past_stop_R": round(float(f["past_stop_before_T1_R"].median()), 2)}), flush=True)
        ex = f[f["reached_T1"]].head(8)
        for r in ex.to_dict("records"):
            print("FOLLOWEX " + json.dumps({"label": label, **r}), flush=True)
    print("FOLLOW DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["slstart:15m-live", "slstart:1h-live"])
