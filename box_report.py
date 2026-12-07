"""
Box (watch-only) signal performance - every row of watch_signals, sliced.

    python box_report.py

Lines start "BOX ". Each slice: n, closed, win%, TP1%, avg R, total R, PF.
Also compares with live (squeeze) signals over the same dates, and rescores
the closed box signals with simple variants (same-day close at 15:20,
first-hour only, etc.) from stored 5m candles to look for improvements.
"""
import json

import numpy as np
import pandas as pd
from sqlalchemy import text

from database import engine


def out(o):
    print("BOX " + json.dumps(o, default=str), flush=True)


def stats(df, r="r_multiple"):
    c = df[df[r].notna()]
    rs = c[r].astype(float)
    wins, losses = rs[rs > 0], rs[rs <= 0]
    return {"n": int(len(df)), "closed": int(len(c)),
            "win%": round(len(wins) / len(c) * 100, 1) if len(c) else None,
            "tp1%": round(c["outcome"].isin(["TP1", "TP2", "TP3", "BE"]).mean() * 100, 1)
            if len(c) and "outcome" in c else None,
            "avgR": round(rs.mean(), 3) if len(c) else None,
            "totR": round(rs.sum(), 2),
            "pf": round(wins.sum() / -losses.sum(), 2) if len(losses) and losses.sum() < 0 else None,
            "mfeR": round(c["mfe_r"].astype(float).mean(), 2) if "mfe_r" in c and len(c) else None}


def boot(rs, n=4000, seed=7):
    rs = np.asarray(rs, dtype=float)
    if len(rs) < 5:
        return None
    rng = np.random.default_rng(seed)
    tot = rng.choice(rs, size=(n, len(rs)), replace=True).sum(axis=1)
    return {"p_loss%": round((tot < 0).mean() * 100, 1),
            "p5": round(float(np.percentile(tot, 5)), 1), "p95": round(float(np.percentile(tot, 95)), 1)}


def bucket(df, col, edges, labels):
    return pd.cut(df[col].astype(float), edges, labels=labels, include_lowest=True)


def main():
    with engine.connect() as c:
        w = pd.read_sql(text("SELECT * FROM watch_signals ORDER BY timestamp"), c)
        live = pd.read_sql(text(
            "SELECT id, timestamp, symbol, direction, status, r_multiple, timeframe, triggered_by "
            "FROM signals WHERE timestamp >= :a ORDER BY timestamp"), c,
            params={"a": w["timestamp"].min() if len(w) else "2026-01-01"})
    if w.empty:
        out({"error": "no watch signals"})
        return
    w["timestamp"] = pd.to_datetime(w["timestamp"])
    w["bar_time"] = pd.to_datetime(w["bar_time"])
    w["day"] = w["timestamp"].dt.date
    w["hour"] = w["bar_time"].dt.hour
    w["risk_pct"] = (w["entry"] - w["sl"]).abs() / w["entry"] * 100
    closed = w[w["r_multiple"].notna()]

    out({"range": [w["timestamp"].min(), w["timestamp"].max()], "setups": w["setup"].value_counts().to_dict(),
         "status": w["status"].value_counts().to_dict()})
    out({"slice": "ALL", **stats(w), "boot": boot(closed["r_multiple"])})
    out({"outcomes": closed["outcome"].value_counts().to_dict()})

    half = closed["timestamp"].sort_values().iloc[len(closed) // 2] if len(closed) else None
    if half is not None:
        out({"slice": "first half", **stats(closed[closed.timestamp < half])})
        out({"slice": "second half", **stats(closed[closed.timestamp >= half])})

    for d, g in w.groupby("direction"):
        out({"slice": f"dir {d}", **stats(g)})
    for m, g in w.groupby(w["timestamp"].dt.to_period("M")):
        out({"slice": f"month {m}", **stats(g)})
    for wk, g in w.groupby(w["timestamp"].dt.to_period("W")):
        out({"slice": f"week {wk}", **stats(g)})
    w["hb"] = pd.cut(w["hour"], [8, 9, 10, 11, 12, 13, 14, 15], labels=["09", "10", "11", "12", "13", "14", "15"])
    for h, g in w.groupby("hb", observed=True):
        out({"slice": f"hour {h}", **stats(g)})
    for col, edges, labels in (
        ("coil_bars", [0, 8, 12, 20, 1e9], ["6-8", "9-12", "13-20", "21+"]),
        ("adx_value", [0, 20, 25, 30, 40, 1e9], ["<20", "20-25", "25-30", "30-40", "40+"]),
        ("rsi_value", [0, 35, 45, 55, 65, 75, 100], ["<35", "35-45", "45-55", "55-65", "65-75", "75+"]),
        ("vol_ratio", [0, 2, 3, 5, 1e9], ["<2", "2-3", "3-5", "5+"]),
        ("composite_score", [0, 0.75, 0.8, 0.85, 0.9, 1.01], ["<.75", ".75-.80", ".80-.85", ".85-.90", ".90+"]),
        ("risk_pct", [0, 0.5, 1, 1.5, 2, 100], ["<0.5%", "0.5-1%", "1-1.5%", "1.5-2%", "2%+"]),
    ):
        if col not in w or w[col].isna().all():
            continue
        w["_b"] = bucket(w, col, edges, labels)
        for b, g in w.groupby("_b", observed=True):
            out({"slice": f"{col} {b}", **stats(g)})
    # why the live rules said no
    w["why"] = w["live_reason"].fillna("").str.extract(r"^([A-Za-z\- ]{3,30})")[0].str.strip()
    for b, g in w.groupby("why"):
        if len(g) >= 3:
            out({"slice": f"live_reason {b}", **stats(g)})
    # symbols
    top = closed.groupby("symbol")["r_multiple"].agg(["count", "sum"]).sort_values("sum")
    out({"worst_symbols": top.head(8).round(2).reset_index().values.tolist(),
         "best_symbols": top.tail(8).round(2).reset_index().values.tolist()})
    # same day as a live signal on the same symbol?
    live["day"] = pd.to_datetime(live["timestamp"]).dt.date
    key = set(zip(live["symbol"], live["day"]))
    w["live_same_day"] = [(s, d) in key for s, d in zip(w["symbol"], w["day"])]
    for b, g in w.groupby("live_same_day"):
        out({"slice": f"live signal same symbol+day={b}", **stats(g)})
    # live squeeze signals over the same period for comparison
    lv = live[live["r_multiple"].notna()].copy()
    lv["outcome"] = None
    lv["mfe_r"] = np.nan
    for tb, g in lv.groupby(lv["triggered_by"].fillna("scanner")):
        out({"slice": f"LIVE {tb} same period", **stats(g), "boot": boot(g["r_multiple"])})
    # MFE: how far did they go before closing
    if "mfe_r" in closed:
        m = closed["mfe_r"].astype(float)
        out({"mfe_dist": {k: round(float((m >= k).mean() * 100), 1) for k in (0.5, 1, 1.5, 2, 2.5, 3, 4)},
             "sl_but_mfe>=1R%": round(float(((closed.outcome == "SL") & (m >= 1)).mean() * 100), 1)})
    # duration
    closed2 = closed.copy()
    closed2["hold_h"] = (pd.to_datetime(closed2["exit_time"]) - closed2["bar_time"]).dt.total_seconds() / 3600
    closed2["sameday"] = pd.to_datetime(closed2["exit_time"]).dt.date == closed2["bar_time"].dt.date
    for b, g in closed2.groupby("sameday"):
        out({"slice": f"closed same day={b}", **stats(g), "avg_hold_h": round(g["hold_h"].mean(), 1)})
    # per-trade list (compact)
    for r in closed.itertuples():
        out({"t": [str(r.bar_time)[:16], r.symbol, r.direction, r.coil_bars, round(r.r_multiple, 2),
                   r.outcome, round(r.mfe_r or 0, 2), (r.live_reason or "")[:40]]})


if __name__ == "__main__":
    main()
