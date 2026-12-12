"""
Same live signals, traded as the stock instead of the option.

    python equity_vs_option.py [--since 2026-11-01]

For every closed live signal (stocks only; indices have no cash equity):
  - entry = cash price at the signal time (last closed 5m candle, Dhan hist_candles)
  - exit  = cash price at the live trade's exit time (same timing as the option trade)
  - stop distance = signal entry - signal stop (on futures before 3 Dec 15:30, the
    distance is kept and moved onto the cash entry)
  - equity R = move / stop distance; equity Rs = move x option quantity (same shares)
  - option R = option P&L / (premium risk x quantity)
Also "equity, stock rules": the backtest's own R for the same trade where matched
is printed by live_vs_bt.py, not here. Lines start "EVO ".
"""
import argparse
import json

import numpy as np
import pandas as pd
from sqlalchemy import text

from database import engine


def out(o):
    print("EVO " + json.dumps(o, default=str), flush=True)


def price_at(c5, ts, after=False):
    """Close of the last 5m candle that closed at or before ts."""
    if c5.empty:
        return None
    done = c5["timestamp"] + pd.Timedelta(minutes=5)
    m = done <= ts
    if not m.any():
        return None
    return float(c5.loc[m, "close"].iloc[-1])


def summ(df, col):
    v = df[col].dropna()
    if v.empty:
        return {"n": 0}
    return {"n": int(len(v)), "win%": round(float((v > 0).mean() * 100), 1),
            "sum": round(float(v.sum()), 2), "avg": round(float(v.mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-11-01")
    a = ap.parse_args()
    with engine.connect() as c:
        s = pd.read_sql(text(
            "SELECT id, timestamp, symbol, asset_class, direction, entry, sl, qty, lots, status, "
            "exit_time, exit_price, r_multiple, opt_entry, opt_risk, opt_pnl, triggered_by "
            "FROM signals WHERE timestamp >= :a AND status NOT IN ('OPEN', 'RUNNING') "
            "AND exit_time IS NOT NULL ORDER BY timestamp"), c, params={"a": a.since})
        syms = sorted(set(s["symbol"]))
        h = pd.read_sql(text(
            "SELECT symbol, timestamp, close FROM hist_candles WHERE timeframe = '5m' "
            "AND timestamp >= :a AND symbol = ANY(:s)"), c,
            params={"a": a.since, "s": syms})
    h["timestamp"] = pd.to_datetime(h["timestamp"])
    by = {k: g.sort_values("timestamp").reset_index(drop=True) for k, g in h.groupby("symbol")}
    rows = []
    for r in s.itertuples():
        if (r.asset_class or "").upper() == "INDEX" or r.symbol in ("NIFTY 50", "BANKNIFTY", "SENSEX", "FINNIFTY"):
            continue
        c5 = by.get(r.symbol, pd.DataFrame(columns=["timestamp", "close"]))
        t0, t1 = pd.Timestamp(r.timestamp), pd.Timestamp(r.exit_time)
        e = price_at(c5, t0)
        x = price_at(c5, t1)
        dist = abs((r.entry or 0) - (r.sl or 0))
        if not e or not x or not dist:
            continue
        sign = 1 if r.direction == "LONG" else -1
        move = (x - e) * sign
        q = int(r.qty or 0)
        opt_r = (r.opt_pnl / (r.opt_risk * q)) if (r.opt_pnl is not None and r.opt_risk and q) else None
        rows.append({"id": r.id, "t": str(t0)[:16], "exit": str(t1)[:16], "sym": r.symbol, "dir": r.direction,
                     "track": "1h" if (r.triggered_by or "") == "one_hour" else "15m",
                     "era": "spot" if t0 >= pd.Timestamp("2026-12-03 15:30") else "futures",
                     "status": r.status, "qty": q,
                     "eq_R": round(move / dist, 3), "eq_rs": round(move * q, 0),
                     "eq_capital": round(e * q, 0), "eq_risk_rs": round(dist * q, 0),
                     "opt_R": round(opt_r, 3) if opt_r is not None else None,
                     "opt_rs": round(r.opt_pnl, 0) if r.opt_pnl is not None else None,
                     "opt_capital": round((r.opt_entry or 0) * q, 0),
                     "opt_risk_rs": round((r.opt_risk or 0) * q, 0)})
    d = pd.DataFrame(rows)
    if d.empty:
        out({"error": "no comparable trades"})
        return
    out({"trades": len(d), "since": a.since, "skipped_index_or_no_data": int(len(s) - len(d))})
    for name, g in [("ALL", d)] + [(f"track {k}", v) for k, v in d.groupby("track")] + \
                   [(f"era {k}", v) for k, v in d.groupby("era")]:
        out({"slice": name, "option_R": summ(g, "opt_R"), "equity_R": summ(g, "eq_R"),
             "option_rs": summ(g, "opt_rs"), "equity_rs_same_shares": summ(g, "eq_rs"),
             "avg_capital_option": round(float(g["opt_capital"].mean()), 0),
             "avg_capital_equity": round(float(g["eq_capital"].mean()), 0),
             "avg_risk_rs_option": round(float(g["opt_risk_rs"].mean()), 0),
             "avg_risk_rs_equity": round(float(g["eq_risk_rs"].mean()), 0)})
    # month
    d["month"] = pd.to_datetime(d["t"]).dt.to_period("M").astype(str)
    for m, g in d.groupby("month"):
        out({"slice": f"month {m}", "option_R": summ(g, "opt_R"), "equity_R": summ(g, "eq_R"),
             "option_rs": summ(g, "opt_rs"), "equity_rs_same_shares": summ(g, "eq_rs")})
    # where option lost but stock made money (premium decay / spread)
    both = d.dropna(subset=["opt_R"])
    out({"option_lost_stock_won": int(((both.opt_R <= 0) & (both.eq_R > 0)).sum()),
         "option_won_stock_lost": int(((both.opt_R > 0) & (both.eq_R <= 0)).sum()),
         "corr_optR_eqR": round(float(np.corrcoef(both.opt_R, both.eq_R)[0, 1]), 2) if len(both) > 2 else None,
         "avg_gap_optR_minus_eqR": round(float((both.opt_R - both.eq_R).mean()), 3)})
    for r in d.sort_values("t").itertuples():
        out({"tr": [r.t, r.sym, r.dir, r.track, r.status, r.eq_R, r.opt_R, r.eq_rs, r.opt_rs]})


if __name__ == "__main__":
    main()
