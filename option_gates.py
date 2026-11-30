"""
Would option IV / OI gates have improved the backtest? (30 Nov 2026, user request,
after a friend's scanner showed "IV 28.3% (RV 24.5%) · OI rising".)

    python option_gates.py [run_prefix=vixcombo]

For every saved backtest trade (15m + One Hour, base and live variants) it
fetches the ATM option of the trade's side (CALL for LONG, PUT for SHORT) for
the entry day from Dhan's expired-options API (/charts/rollingoption, 5-min,
one day per call - longer ranges are refused), then measures at the last bar
that had closed before entry:

    iv        ATM option implied volatility (%)
    rv20      20-session realised volatility of the underlying (daily closes, %)
    iv_rv     iv / rv20
    oi_1h     % change of the ATM option's OI over the previous 12 bars (1 hour)
    oi_day    % change of its OI since the day's first bar
    iv_day    change of IV since the first bar (points)

and re-scores each gate as a filter on the existing trades (a gate can only
remove trades, so this is exact for the trades that remain). Prints GATE lines.
Fetched days are cached in table opt_roll_cache, so a rerun is cheap.
"""
import json
import math
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import text

from backtest import monte_carlo, stats
from database import engine
from dhan_data import DhanData, DhanError

FIELDS = ["close", "iv", "oi", "spot", "strike"]
INDEX = {  # our symbol -> (securityId, segment, expiryFlag)
    "NIFTY 50": (13, "NSE_FNO", "WEEK"), "NIFTY": (13, "NSE_FNO", "WEEK"),
    "NIFTY BANK": (25, "NSE_FNO", "MONTH"), "BANKNIFTY": (25, "NSE_FNO", "MONTH"),
    "SENSEX": (51, "BSE_FNO", "WEEK"),
}


def latest(label):
    with engine.connect() as c:
        rid = c.execute(text("SELECT run_id FROM backtest_trades WHERE label = :l "
                             "ORDER BY created_at DESC LIMIT 1"), {"l": label}).scalar()
        if rid is None:
            return pd.DataFrame()
        return pd.read_sql(text("SELECT symbol, direction, entry_time, r FROM backtest_trades "
                                "WHERE label = :l AND run_id = :r ORDER BY entry_time"),
                           c, params={"l": label, "r": rid})


def ensure_cache():
    with engine.begin() as c:
        c.execute(text("CREATE TABLE IF NOT EXISTS opt_roll_cache (symbol TEXT, day TEXT, side TEXT, "
                       "payload TEXT, PRIMARY KEY (symbol, day, side))"))


def cached(symbol, day, side):
    with engine.connect() as c:
        v = c.execute(text("SELECT payload FROM opt_roll_cache WHERE symbol=:s AND day=:d AND side=:o"),
                      {"s": symbol, "d": day, "o": side}).scalar()
    return None if v is None else json.loads(v)


def store(symbol, day, side, payload):
    with engine.begin() as c:
        c.execute(text("DELETE FROM opt_roll_cache WHERE symbol=:s AND day=:d AND side=:o"),
                  {"s": symbol, "d": day, "o": side})
        c.execute(text("INSERT INTO opt_roll_cache VALUES (:s, :d, :o, :p)"),
                  {"s": symbol, "d": day, "o": side, "p": json.dumps(payload)})


def fetch(dh, ids, symbol, day, side):
    hit = cached(symbol, day, side)
    if hit is not None:
        return hit
    if symbol in INDEX:
        sid, seg, flag = INDEX[symbol]
        inst = "OPTIDX"
    else:
        if symbol not in ids:
            return {}
        sid, seg, flag, inst = int(ids[symbol][0]), "NSE_FNO", "MONTH", "OPTSTK"
    nxt = (datetime.strptime(day, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    body = {"exchangeSegment": seg, "securityId": sid, "instrument": inst, "expiryFlag": flag,
            "expiryCode": 1, "strike": "ATM", "drvOptionType": side, "requiredData": FIELDS,
            "fromDate": day, "toDate": nxt, "interval": "5"}
    payload = {}
    for attempt in range(2):
        try:
            d = dh._call("POST", "/charts/rollingoption", body, retries=3)
            dd = (d or {}).get("data") or {}
            payload = (dd.get("ce") if side == "CALL" else dd.get("pe")) or {}
            break
        except DhanError as exc:
            if attempt == 0 and inst == "OPTIDX" and flag == "WEEK":
                body["expiryFlag"] = "MONTH"
                continue
            print(f"OPTFAIL {symbol} {day} {side}: {str(exc)[:120]}", flush=True)
            payload = {"error": str(exc)[:200]}
    store(symbol, day, side, payload)
    return payload


def daily_closes(symbol):
    with engine.connect() as c:
        df = pd.read_sql(text("SELECT timestamp, close FROM hist_candles WHERE symbol=:s AND "
                              "timeframe='1d' ORDER BY timestamp"), c, params={"s": symbol})
    if not len(df):
        return pd.Series(dtype=float)
    return pd.Series(df["close"].astype(float).values, index=pd.to_datetime(df["timestamp"]).dt.date)


def measure(payload, entry_time, closes):
    out = {}
    ts = payload.get("timestamp") or []
    if not ts:
        return out
    t = pd.to_datetime(pd.Series(ts), unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = pd.DataFrame({"t": t})
    for f in ("iv", "oi", "close"):
        v = payload.get(f) or []
        df[f] = pd.to_numeric(pd.Series(v[:len(df)] + [None] * max(0, len(df) - len(v))), errors="coerce")
    # last bar whose 5 minutes had finished before the entry
    known = df[df["t"] + timedelta(minutes=5) <= entry_time]
    if not len(known):
        return out
    now = known.iloc[-1]
    first = df.iloc[0]
    back = known.iloc[max(0, len(known) - 13)]
    if pd.notna(now["iv"]) and now["iv"] > 0:
        out["iv"] = float(now["iv"])
        if pd.notna(first["iv"]) and first["iv"] > 0:
            out["iv_day"] = float(now["iv"] - first["iv"])
    if pd.notna(now["oi"]) and now["oi"] > 0:
        if pd.notna(back["oi"]) and back["oi"] > 0:
            out["oi_1h"] = float((now["oi"] / back["oi"] - 1) * 100)
        if pd.notna(first["oi"]) and first["oi"] > 0:
            out["oi_day"] = float((now["oi"] / first["oi"] - 1) * 100)
    c = closes[closes.index < entry_time.date()].tail(21)
    if len(c) >= 15:
        lr = np.diff(np.log(c.values))
        rv = float(np.std(lr, ddof=1) * math.sqrt(252) * 100)
        if rv > 0:
            out["rv20"] = rv
            if "iv" in out:
                out["iv_rv"] = out["iv"] / rv
    return out


def report(name, df):
    rs = df["r"].tolist()
    if len(df) < 10:
        print("GATE " + json.dumps({"name": name, "n": len(df), "note": "too few"}), flush=True)
        return
    half = df["entry_time"].sort_values().iloc[len(df) // 2]
    h1 = stats(df[df["entry_time"] < half]["r"].tolist())
    h2 = stats(df[df["entry_time"] >= half]["r"].tolist())
    mc = monte_carlo(rs)
    s = stats(rs)
    print("GATE " + json.dumps({"name": name, "n": s["n"], "win%": s["win%"], "avgR": s["avgR"],
                                "totalR": s["totalR"], "PF": s["PF"], "P_loss%": mc.get("prob_loss%"),
                                "DD_p50": mc.get("maxDD_p50"), "h1": h1.get("avgR"), "h2": h2.get("avgR")}),
          flush=True)


def main(argv):
    prefix = argv[0] if argv else "vixcombo"
    tracks = {"15m-base": f"{prefix}:15m-base", "15m-live": f"{prefix}:15m-vix25+tsmom60",
              "1h-base": f"{prefix}:1h-base", "1h-live": f"{prefix}:1h-vix25"}
    frames = {k: latest(v) for k, v in tracks.items()}
    for k, v in frames.items():
        print(f"OPTGATES {k}: {len(v)} trades", flush=True)
    allt = pd.concat([v for v in frames.values() if len(v)], ignore_index=True)
    allt["entry_time"] = pd.to_datetime(allt["entry_time"])
    keys = sorted({(r.symbol, r.entry_time.strftime("%Y-%m-%d"), "CALL" if r.direction == "LONG" else "PUT")
                   for r in allt.itertuples()})
    print(f"OPTGATES {len(keys)} symbol-days to fetch", flush=True)
    ensure_cache()
    dh = DhanData()
    dh.login()
    ids = dh.instrument_map(sorted({k[0] for k in keys if k[0] not in INDEX}))
    data = {}
    for n, (sym, day, side) in enumerate(keys, 1):
        data[(sym, day, side)] = fetch(dh, ids, sym, day, side)
        if n % 50 == 0:
            print(f"OPTGATES fetched {n}/{len(keys)} (api calls {dh.calls})", flush=True)
    closes = {s: daily_closes(s) for s in {k[0] for k in keys}}

    def enrich(df):
        df = df.copy()
        df["entry_time"] = pd.to_datetime(df["entry_time"])
        rows = []
        for r in df.itertuples():
            side = "CALL" if r.direction == "LONG" else "PUT"
            rows.append(measure(data.get((r.symbol, r.entry_time.strftime("%Y-%m-%d"), side)) or {},
                                r.entry_time, closes.get(r.symbol, pd.Series(dtype=float))))
        m = pd.DataFrame(rows, index=df.index)
        for col in ("iv", "rv20", "iv_rv", "oi_1h", "oi_day", "iv_day"):
            df[col] = m[col] if col in m else np.nan
        return df

    gates = [
        ("all trades", lambda d: d),
        ("has IV data", lambda d: d[d["iv"].notna()]),
        ("IV > RV", lambda d: d[d["iv_rv"] > 1.0]),
        ("IV <= RV", lambda d: d[d["iv_rv"] <= 1.0]),
        ("IV/RV 0.9-1.3", lambda d: d[(d["iv_rv"] >= 0.9) & (d["iv_rv"] <= 1.3)]),
        ("IV/RV <= 1.2", lambda d: d[d["iv_rv"] <= 1.2]),
        ("IV/RV >= 1.2", lambda d: d[d["iv_rv"] >= 1.2]),
        ("OI rising 1h", lambda d: d[d["oi_1h"] > 0]),
        ("OI falling 1h", lambda d: d[d["oi_1h"] <= 0]),
        ("OI rising today", lambda d: d[d["oi_day"] > 0]),
        ("OI rising 1h >= 5%", lambda d: d[d["oi_1h"] >= 5]),
        ("IV rising today", lambda d: d[d["iv_day"] > 0]),
        ("IV > RV + OI rising 1h", lambda d: d[(d["iv_rv"] > 1.0) & (d["oi_1h"] > 0)]),
        ("IV/RV<=1.2 + OI rising 1h", lambda d: d[(d["iv_rv"] <= 1.2) & (d["oi_1h"] > 0)]),
    ]
    for k, df in frames.items():
        if not len(df):
            continue
        e = enrich(df)
        cov = e["iv"].notna().mean() * 100
        print(f"OPTGATES {k}: IV coverage {cov:.0f}% | median IV {e['iv'].median():.1f} "
              f"RV {e['rv20'].median():.1f} IV/RV {e['iv_rv'].median():.2f} OI1h {e['oi_1h'].median():.1f}%",
              flush=True)
        for name, fn in gates:
            report(f"{k} | {name}", fn(e))
        # bucket view: how R varies with IV/RV and OI change
        for col, bins in (("iv_rv", [0, 0.8, 1.0, 1.2, 1.5, 99]), ("oi_1h", [-999, -5, 0, 5, 15, 9999])):
            b = pd.cut(e[col], bins=bins)
            g = e.groupby(b, observed=True)["r"].agg(["count", "mean", "sum"]).round(3)
            print(f"OPTBUCKET {k} {col} " + json.dumps({str(i): list(v) for i, v in g.iterrows()}), flush=True)
    print("OPTGATES DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
