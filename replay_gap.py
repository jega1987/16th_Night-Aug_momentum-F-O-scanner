"""
Replay one live rejection against the backtest's inputs (4 Dec 2026: KOTAKBANK
LONG 10:10 taken by the backtest, rejected live by the gap filter).

    python replay_gap.py --symbol KOTAKBANK --day 2026-12-04 --bar 10:05

Runs FilterEngine.apply_all on the same 5-minute bar with:
  A. backtest data (hist_candles, Dhan), full depth     - what the backtest saw
  B. the same data cut to the last N sessions           - live after the purge
  C. the live store (candles table) as it stood then    - rows written before the bar
and prints started / range / ATR / day open / result for each. Lines start "RPL ".
"""
import argparse
import json
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import text

from database import engine


def log(obj):
    print("RPL " + (json.dumps(obj, default=str) if not isinstance(obj, str) else obj), flush=True)


SQZ_TF = "15m"
HIST_BARS = None
RULES = None


def completed_15m(store, df):
    sq = store.resample(df, SQZ_TF)
    if sq.empty:
        return sq
    last_5m = pd.Timestamp(df["timestamp"].iloc[-1])
    if pd.Timestamp(sq["timestamp"].iloc[-1]) + timedelta(minutes=int(SQZ_TF[:-1])) > last_5m + timedelta(minutes=5):
        sq = sq.iloc[:-1]
    return sq.reset_index(drop=True)


def run(name, d5, cfg, filters, store, symbol, bar_ts):
    from indicators import atr
    d5 = d5[pd.to_datetime(d5["timestamp"]) <= bar_ts].copy()
    d5 = d5[(d5["timestamp"].dt.time >= datetime.strptime("09:15", "%H:%M").time())
            & (d5["timestamp"].dt.time < datetime.strptime("15:30", "%H:%M").time())]
    d5 = d5.drop_duplicates("timestamp").tail(HIST_BARS or cfg.SQUEEZE_HISTORY_BARS).reset_index(drop=True)
    if d5.empty or pd.Timestamp(d5["timestamp"].iloc[-1]) != bar_ts:
        log({"case": name, "error": "bar missing", "last": None if d5.empty else d5["timestamp"].iloc[-1]})
        return
    sq = completed_15m(store, d5)
    if RULES is not None:
        with RULES():
            res = filters.apply_all(d5, htf=None, oi={"change_pct": 0.0}, symbol=symbol, sqz_df=sq)
    else:
        res = filters.apply_all(d5, htf=None, oi={"change_pct": 0.0}, symbol=symbol, sqz_df=sq)
    day = bar_ts.normalize()
    todays = d5[d5["timestamp"] >= day]
    try:
        atr15 = float(atr(sq, cfg.ATR_LENGTH).iloc[-1])
    except Exception:
        atr15 = None
    m = res.meta
    log({"case": name, "bars5": len(d5), "bars15": len(sq),
         "first": str(d5["timestamp"].iloc[0]), "sessions": int(d5["timestamp"].dt.normalize().nunique()),
         "squeeze_start": m.get("squeeze_start"), "coil_state": m.get("coil_state"),
         "hi": m.get("squeeze_high"), "lo": m.get("squeeze_low"), "squeeze_bars": m.get("squeeze_bars"),
         "breakout_at": m.get("breakout_at"),
         "day_open": float(todays["open"].iloc[0]) if len(todays) else None,
         "atr15": round(atr15, 3) if atr15 else None,
         "gap_limit": round(cfg.GAP_MAX_ATR * atr15, 3) if atr15 else None,
         "direction": res.direction, "passed": res.passed, "reason": res.reason,
         "scores": {k: round(float(v), 2) for k, v in (res.scores or {}).items()}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="KOTAKBANK")
    ap.add_argument("--day", default="2026-12-04")
    ap.add_argument("--bar", default="10:05", help="start time of the 5m bar that closed into the signal")
    ap.add_argument("--walk", default="", help="comma list of bar times: replay live store + backtest data at each")
    ap.add_argument("--one-hour", action="store_true", help="One Hour track rules (60m squeeze)")
    args = ap.parse_args()
    global SQZ_TF, HIST_BARS, RULES
    if args.one_hour:
        from scanner import one_hour_rules, ONEHOUR_HISTORY_BARS
        SQZ_TF, HIST_BARS, RULES = "60m", ONEHOUR_HISTORY_BARS, one_hour_rules
    from config import cfg
    from candle_store import CandleStore
    from filters import FilterEngine
    sym = args.symbol
    bar_ts = pd.Timestamp(f"{args.day} {args.bar}")
    day = bar_ts.normalize()
    store = CandleStore.__new__(CandleStore)
    for k, v in {"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60}.items():
        setattr(cfg, k, v)
    filters = FilterEngine(cfg)
    log({"cfg": {k: getattr(cfg, k, None) for k in (
        "BREAKOUT_MODE", "SQUEEZE_TIMEFRAME", "REQUIRE_INTRADAY_SQUEEZE", "GAP_FILTER", "GAP_MAX_ATR",
        "GAP_MODE", "COIL_MEMORY_BARS", "BREAKOUT_VALID_BARS", "MIN_SQUEEZE_BARS",
        "SQUEEZE_RANGE_MAX_BARS", "SQUEEZE_DETECTOR", "SQUEEZE_HISTORY_BARS", "ATR_LENGTH",
        "ONE_BREAK_PER_COIL", "HARD_FAIL_FACTORS")}})

    with engine.connect() as c:
        # what live logged
        logs = pd.read_sql(text("SELECT timestamp, timeframe, squeeze_bars, close, passed, rejection_reason "
                                "FROM scan_logs WHERE symbol = :s AND timestamp >= :a AND timestamp < :b "
                                "ORDER BY timestamp"), c,
                           params={"s": sym, "a": day + timedelta(hours=9, minutes=15),
                                   "b": day + timedelta(hours=16)})
        for r in logs.itertuples():
            log({"live_log": str(r.timestamp), "tf": r.timeframe, "sqz_bars": r.squeeze_bars,
                 "close": r.close, "passed": r.passed, "reason": r.rejection_reason})
        hist = pd.read_sql(text("SELECT timestamp, open, high, low, close, volume FROM hist_candles "
                                "WHERE symbol = :s AND timeframe = '5m' AND timestamp >= :a AND timestamp < :b "
                                "ORDER BY timestamp"), c,
                           params={"s": sym, "a": day - timedelta(days=40), "b": day + timedelta(days=1)})
        live = pd.read_sql(text("SELECT id, timestamp, open, high, low, close, volume FROM candles "
                                "WHERE symbol = :s AND timeframe = '5m' ORDER BY timestamp"), c,
                           params={"s": sym})
    hist["timestamp"] = pd.to_datetime(hist["timestamp"])
    live["timestamp"] = pd.to_datetime(live["timestamp"])
    log({"hist_rows": len(hist), "hist_first": hist["timestamp"].min(), "hist_last": hist["timestamp"].max()})
    log({"live_rows": len(live), "live_first": live["timestamp"].min() if len(live) else None,
         "live_last": live["timestamp"].max() if len(live) else None})

    if args.walk:
        times = args.walk.split(",") if args.walk != "all" else \
            [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in range(0, 60, 5)
             if (9, 15) <= (h, m) <= (15, 10)]
        for t in times:
            bt = pd.Timestamp(f"{args.day} {t.strip()}")
            run(f"W {t} backtest", hist, cfg, filters, store, sym, bt)
            r = live[live["timestamp"] == bt]
            if len(r):
                run(f"W {t} live-asof", live[live["id"] <= int(r["id"].iloc[0])], cfg, filters, store, sym, bt)
        return

    # A / B: backtest data, full and cut
    run("A backtest data, full depth", hist, cfg, filters, store, sym, bar_ts)
    sessions = sorted(hist["timestamp"].dt.normalize().unique())
    for n in (2, 3, 4, 5, 8):
        keep = sessions[-n:] if n <= len(sessions) else sessions
        cut = hist[hist["timestamp"].dt.normalize() >= keep[0]]
        run(f"B backtest data, last {n} sessions", cut, cfg, filters, store, sym, bar_ts)

    # C: live store as it was when the bar closed (rows inserted up to that bar's own row)
    if len(live):
        row = live[live["timestamp"] == bar_ts]
        if len(row):
            seen = live[live["id"] <= int(row["id"].iloc[0])]
            run("C live store as of the bar", seen, cfg, filters, store, sym, bar_ts)
        run("C2 live store now (all rows)", live, cfg, filters, store, sym, bar_ts)
        # candle-by-candle difference for the session
        a = hist[hist["timestamp"].dt.normalize() >= sessions[-3]].set_index("timestamp")
        b = live.set_index("timestamp")
        j = a.join(b, how="inner", lsuffix="_bt", rsuffix="_live")
        diffs = []
        for t, r in j.iterrows():
            d = max(abs(r[f"{k}_bt"] - r[f"{k}_live"]) for k in ("open", "high", "low", "close"))
            if d > 0.05:
                diffs.append({"t": str(t), **{f"{k}": [r[f"{k}_bt"], r[f"{k}_live"]]
                                              for k in ("open", "high", "low", "close")}})
        log({"ohlc_compare_bars": len(j), "bars_differing_gt_0.05": len(diffs), "examples": diffs[:12]})
        only_bt = sorted(set(a.index) - set(b.index))
        log({"bars_missing_in_live": len(only_bt), "examples": [str(x) for x in only_bt[:12]]})


if __name__ == "__main__":
    main()
