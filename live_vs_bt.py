"""
Live paper trades vs the backtest on the SAME days (3 Dec 2026, user: "backtest
result vs real trade result is not matching").

    python live_vs_bt.py --topup                 # add Dhan candles up to yesterday to hist_candles
    python live_vs_bt.py --compare --since 2026-11-01 --bt-label livecheck

--topup  appends 5m / 15m / 1d Dhan candles after the last stored bar of each
         symbol (the backtest history stopped on the 15 Nov load).
--compare lists every live signal (15m track and One Hour) since --since and
         the backtest trade on the same symbol / day / direction, if any, with
         both R values and exit reasons; then backtest trades the live scanner
         did not take, and per-period totals. Prints CMP lines.

The 15m live rules changed on 30 Nov (VIX + 60-day trend); earlier live 15m
signals are compared with the "15m-old" variant, later ones with "15m-live".
"""
import argparse
import json
import sys
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import text

from database import engine

CHANGE_15M = datetime(2026, 11, 30)


def log(obj):
    print("CMP " + (json.dumps(obj, default=str) if not isinstance(obj, str) else obj), flush=True)


# ------------------------------------------------------------------ topup -- #
def topup():
    from dhan_data import DhanData
    dh = DhanData()
    dh.login()
    with engine.connect() as c:
        last = pd.read_sql(text("SELECT symbol, timeframe, MAX(timestamp) AS ts FROM hist_candles "
                                "WHERE timeframe IN ('5m','15m','1d') GROUP BY symbol, timeframe"), c)
    syms = sorted(last["symbol"].unique())
    ids = dh.instrument_map(syms)
    # include today's session once the market has closed (nightly run)
    from clock import now_naive
    now = now_naive()
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if now.hour * 60 + now.minute >= 15 * 60 + 35:
        today = today + timedelta(days=1)
    added = 0
    for n, s in enumerate(syms, 1):
        if s not in ids:
            continue
        sid, seg, inst = ids[s]
        for tf in ("5m", "15m", "1d"):
            row = last[(last["symbol"] == s) & (last["timeframe"] == tf)]
            if not len(row):
                continue
            ts = pd.Timestamp(row["ts"].iloc[0]).to_pydatetime()
            if ts.date() >= (today - timedelta(days=1)).date():
                continue
            try:
                if tf == "1d":
                    df = dh.daily(sid, seg, inst, ts.date(), today.date())
                else:
                    df = dh.intraday(sid, seg, inst, ts.replace(hour=9, minute=0), today,
                                     interval=5 if tf == "5m" else 15)
            except Exception as exc:
                log(f"topup {s} {tf} failed: {str(exc)[:120]}")
                continue
            if df is None or not len(df):
                continue
            df = df.copy()
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            try:
                df["timestamp"] = df["timestamp"].dt.tz_localize(None)
            except TypeError:
                pass
            df = df[(df["timestamp"] > ts) & (df["timestamp"] < today)]
            if not len(df):
                continue
            rows = [{"symbol": s, "timeframe": tf, "timestamp": r.timestamp.to_pydatetime(),
                     "open": float(r.open), "high": float(r.high), "low": float(r.low),
                     "close": float(r.close), "volume": float(getattr(r, "volume", 0) or 0),
                     "oi": None, "source": "dhan_spot"} for r in df.itertuples()]
            with engine.begin() as c:
                c.execute(text("INSERT INTO hist_candles (symbol, timeframe, timestamp, open, high, low, "
                               "close, volume, oi, source) VALUES (:symbol, :timeframe, :timestamp, :open, "
                               ":high, :low, :close, :volume, :oi, :source) "
                               "ON CONFLICT (symbol, timeframe, timestamp) DO NOTHING"), rows)
            added += len(rows)
        if n % 25 == 0:
            log(f"topup {n}/{len(syms)} symbols, {added} rows")
    log(f"topup done: {added} rows")


# ---------------------------------------------------------------- compare -- #
def bt_trades(label):
    with engine.connect() as c:
        rid = c.execute(text("SELECT run_id FROM backtest_trades WHERE label = :l "
                             "ORDER BY created_at DESC LIMIT 1"), {"l": label}).scalar()
        if rid is None:
            return pd.DataFrame()
        df = pd.read_sql(text("SELECT symbol, direction, entry_time, exit_time, exit_reason, r, entry, risk "
                              "FROM backtest_trades WHERE label = :l AND run_id = :r"),
                         c, params={"l": label, "r": rid})
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    return df


def compare(since, label):
    with engine.connect() as c:
        live = pd.read_sql(text("SELECT id, timestamp, symbol, timeframe, direction, entry, sl, status, "
                                "exit_price, exit_time, r_multiple, pnl, opt_pnl, option_blocked, notes "
                                "FROM signals WHERE timestamp >= :s ORDER BY timestamp"),
                           c, params={"s": since})
    live["timestamp"] = pd.to_datetime(live["timestamp"])
    live["track"] = live["timeframe"].apply(lambda t: "1h" if t == "1h" else "15m")
    bt = {k: bt_trades(f"{label}:{k}") for k in ("15m-live", "15m-old", "1h-live", "1h-old")}
    for k, v in bt.items():
        log(f"backtest {k}: {len(v)} trades")
    last_bt_day = max((v["entry_time"].max() for v in bt.values() if len(v)), default=None)
    log(f"backtest data ends {last_bt_day}")

    def variant(track, ts):
        if track == "1h":
            return "1h-live" if ts >= datetime(2026, 11, 30) else "1h-old"
        return "15m-live" if ts >= CHANGE_15M else "15m-old"

    used = {k: set() for k in bt}
    rows = []
    for r in live.itertuples():
        v = variant(r.track, r.timestamp)
        b = bt.get(v, pd.DataFrame())
        m = b[(b["symbol"] == r.symbol) & (b["direction"] == r.direction) &
              (b["entry_time"].dt.date == r.timestamp.date())] if len(b) else b
        bm = None
        if len(m):
            m = m.assign(gap=(m["entry_time"] - r.timestamp).abs()).sort_values("gap")
            bm = m.iloc[0]
            used[v].add(bm.name)
        rows.append({"day": r.timestamp.date(), "time": r.timestamp.strftime("%H:%M"), "track": r.track,
                     "symbol": r.symbol, "dir": r.direction, "live_R": None if pd.isna(r.r_multiple) else round(float(r.r_multiple), 2),
                     "live_status": r.status, "opt_pnl": None if pd.isna(r.opt_pnl) else round(float(r.opt_pnl)),
                     "blocked": bool(r.option_blocked), "note": (r.notes or "")[:60],
                     "bt": v, "bt_time": None if bm is None else bm["entry_time"].strftime("%H:%M"),
                     "bt_R": None if bm is None else round(float(bm["r"]), 2),
                     "bt_exit": None if bm is None else bm["exit_reason"]})
    for x in rows:
        log({"live": x})
    df = pd.DataFrame(rows)
    if not len(df):
        log("no live signals since --since")
    for (track, v), g in (df.groupby(["track", "bt"]) if len(df) else []):
        matched = g[g["bt_R"].notna()]
        b = bt.get(v, pd.DataFrame())
        b = b[(b["entry_time"] >= pd.Timestamp(g["day"].min())) &
              (b["entry_time"] < pd.Timestamp(g["day"].max()) + pd.Timedelta(days=1))] if len(b) else b
        missed = b[~b.index.isin(used[v])] if len(b) else b
        log({"summary": v, "live_trades": len(g), "live_R_sum": round(float(g["live_R"].fillna(0).sum()), 2),
             "live_opt_pnl": round(float(g["opt_pnl"].fillna(0).sum())),
             "matched_in_backtest": len(matched), "live_R_matched": round(float(matched["live_R"].fillna(0).sum()), 2),
             "bt_R_matched": round(float(matched["bt_R"].sum()), 2),
             "live_only": int(g["bt_R"].isna().sum()), "bt_trades_same_days": len(b),
             "bt_R_same_days": round(float(b["r"].sum()), 2) if len(b) else 0,
             "bt_only": len(missed)})
        for m in missed.head(40).itertuples():
            log({"bt_only": v, "symbol": m.symbol, "dir": m.direction, "time": str(m.entry_time),
                 "R": round(float(m.r), 2), "exit": m.exit_reason})
    # every backtest trade since --since that no live signal matched, also on
    # days the live scanner took nothing
    for v, b in bt.items():
        if not len(b):
            continue
        b2 = b[b["entry_time"] >= pd.Timestamp(since)]
        for m in b2[~b2.index.isin(used[v])].itertuples():
            log({"bt_unmatched": v, "symbol": m.symbol, "dir": m.direction, "time": str(m.entry_time),
                 "R": round(float(m.r), 2), "exit": m.exit_reason})
    log("DONE")


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--topup", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--since", default="2026-11-01")
    ap.add_argument("--bt-label", default="livecheck")
    a = ap.parse_args(argv)
    if a.topup:
        topup()
    if a.compare:
        compare(a.since, a.bt_label)


if __name__ == "__main__":
    main(sys.argv[1:])
