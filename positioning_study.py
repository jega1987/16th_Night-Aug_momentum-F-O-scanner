"""
Step 1 of the OI / IV study (2 Dec 2026, user's document "To measure Open Interest and IV").

    python positioning_study.py [label15 label1h]
        default: slstart:15m-live slstart:1h-live (falls back to vixcombo live labels)

Measured at the last 5-min bar that had closed before each backtest entry, on
FIXED strikes (the rolling ATM data is re-mapped strike by strike, so a moving
ATM never mixes two strikes - last night's ATM-only figures did):

  opp_day / opp_1h   % OI change, ATM + 1-OTM strikes on the OPPOSING side
                     (calls for a CALL signal, puts for a PUT) since the first bar / over 1 h
  sup_day / sup_1h   same on the SUPPORTING side (puts for a CALL, calls for a PUT)
  ivp / ivr          90-day IV Percentile and IV Rank of the ATM call IV
                     (history = ATM call IV at the close, sampled every 5th session)
  fut_z / fut_px     futures OI Z-score (daily % change vs prior 20 sessions) and price
                     change of the PREVIOUS session, Kite continuous futures (rollover days masked)
  pos_score          0.4*unwind + 0.3*writing + 0.3*fut_z_signed, fixed weights, no fitting

Then every gate is scored as a filter on the saved trades (exact: gates only remove trades).
Prints POS / POSGATE / POSBUCKET lines. Data cached in opt_roll_cache2.
"""
import json
import math
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import text

from backtest import monte_carlo, stats
from database import engine
from dhan_data import DhanData, DhanError

INDEX = {"NIFTY 50": (13, "NSE_FNO", "WEEK", "NIFTY"), "NIFTY": (13, "NSE_FNO", "WEEK", "NIFTY"),
         "NIFTY BANK": (25, "NSE_FNO", "MONTH", "BANKNIFTY"), "BANKNIFTY": (25, "NSE_FNO", "MONTH", "BANKNIFTY"),
         "SENSEX": (51, "BSE_FNO", "WEEK", None)}
RELS = [-2, -1, 0, 1, 2]


def log(tag, obj):
    print(tag + " " + (json.dumps(obj, default=str) if not isinstance(obj, str) else obj), flush=True)


# ---------------------------------------------------------------- data -- #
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
        c.execute(text("CREATE TABLE IF NOT EXISTS opt_roll_cache2 (k TEXT PRIMARY KEY, payload TEXT)"))


def cget(k):
    with engine.connect() as c:
        v = c.execute(text("SELECT payload FROM opt_roll_cache2 WHERE k = :k"), {"k": k}).scalar()
    return None if v is None else json.loads(v)


def cput(k, payload):
    with engine.begin() as c:
        c.execute(text("DELETE FROM opt_roll_cache2 WHERE k = :k"), {"k": k})
        c.execute(text("INSERT INTO opt_roll_cache2 VALUES (:k, :p)"), {"k": k, "p": json.dumps(payload)})


class Fetcher:
    def __init__(self):
        self.dh = DhanData()
        self.dh.login()
        self.ids = {}
        self.fails = 0

    def map_ids(self, symbols):
        self.ids = self.dh.instrument_map([s for s in symbols if s not in INDEX])

    def roll(self, symbol, day, side, rel, interval="5", fields=("close", "iv", "oi", "strike")):
        k = f"{symbol}|{day}|{side}|{rel}|{interval}"
        hit = cget(k)
        if hit is not None:
            return hit
        if symbol in INDEX:
            sid, seg, flag, _ = INDEX[symbol]
            inst = "OPTIDX"
        else:
            if symbol not in self.ids:
                return {}
            sid, seg, flag, inst = int(self.ids[symbol][0]), "NSE_FNO", "MONTH", "OPTSTK"
        strike = "ATM" if rel == 0 else f"ATM{rel:+d}"
        nxt = (datetime.strptime(day, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        body = {"exchangeSegment": seg, "securityId": sid, "instrument": inst, "expiryFlag": flag,
                "expiryCode": 1, "strike": strike, "drvOptionType": side, "requiredData": list(fields),
                "fromDate": day, "toDate": nxt, "interval": interval}
        payload = {}
        for attempt in range(2):
            try:
                d = self.dh._call("POST", "/charts/rollingoption", body, retries=3)
                dd = (d or {}).get("data") or {}
                payload = (dd.get("ce") if side == "CALL" else dd.get("pe")) or {}
                break
            except DhanError as exc:
                if attempt == 0 and inst == "OPTIDX" and body["expiryFlag"] == "WEEK":
                    body["expiryFlag"] = "MONTH"
                    continue
                self.fails += 1
                payload = {"error": str(exc)[:160]}
        cput(k, payload)
        return payload


def to_frame(p):
    ts = p.get("timestamp") or []
    if not ts:
        return pd.DataFrame()
    t = pd.to_datetime(pd.Series(ts), unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = pd.DataFrame({"t": t})
    for f in ("iv", "oi", "strike", "close"):
        v = list(p.get(f) or [])
        df[f] = pd.to_numeric(pd.Series(v[:len(df)] + [None] * max(0, len(df) - len(v))), errors="coerce")
    return df


def strike_oi(frames):
    """{(strike): Series(oi indexed by bar time)} from rolling ATM-relative frames of one side."""
    out = {}
    for df in frames:
        if not len(df):
            continue
        for k, g in df.dropna(subset=["strike", "oi"]).groupby("strike"):
            s = g.set_index("t")["oi"]
            out[float(k)] = s if float(k) not in out else out[float(k)].combine_first(s)
    return out


def oi_change(series_by_strike, strikes, t_now, t_ref):
    now = ref = 0.0
    for k in strikes:
        s = series_by_strike.get(float(k))
        if s is None or t_now not in s.index or t_ref not in s.index:
            return np.nan
        now += float(s[t_now])
        ref += float(s[t_ref])
    return (now / ref - 1) * 100 if ref > 0 else np.nan


# ---------------------------------------------------------- futures (Kite) -- #
def kite_futures(symbols, start, end):
    out = {}
    try:
        from kiteconnect import KiteConnect
        from config import cfg
        with engine.connect() as c:
            tok = c.execute(text("SELECT access_token FROM broker_tokens WHERE broker = 'kite' "
                                 "ORDER BY issued_at DESC LIMIT 1")).scalar()
        if not tok or not cfg.KITE_API_KEY:
            log("POS", "no Kite token - futures OI part skipped")
            return out
        kite = KiteConnect(api_key=cfg.KITE_API_KEY)
        kite.set_access_token(tok)
        ins = pd.DataFrame(kite.instruments("NFO"))
        fut = ins[ins["instrument_type"] == "FUT"].sort_values("expiry")
        import time as _t
        for s in symbols:
            name = INDEX[s][3] if s in INDEX else s
            if not name:
                continue
            row = fut[fut["name"] == name].head(1)
            if not len(row):
                continue
            try:
                rows = kite.historical_data(int(row["instrument_token"].iloc[0]), start, end, "day",
                                            continuous=True, oi=True)
                d = pd.DataFrame(rows)
                if len(d):
                    d["day"] = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.date
                    out[s] = d[["day", "close", "oi"]].reset_index(drop=True)
            except Exception as exc:
                log("POS", f"kite {s} failed: {str(exc)[:120]}")
            _t.sleep(0.4)
    except Exception as exc:
        log("POS", f"Kite futures part skipped: {str(exc)[:200]}")
    return out


def fut_features(d):
    d = d.copy()
    d["doi"] = d["oi"].pct_change() * 100
    d["dpx"] = d["close"].pct_change() * 100
    dd = pd.to_datetime(pd.Series(d["day"]))
    # mask rollover: last 5 sessions of each month + first 2 of the next (monthly expiry week)
    ym = dd.dt.to_period("M")
    pos_from_end = d.groupby(ym.values).cumcount(ascending=False)
    pos_from_start = d.groupby(ym.values).cumcount()
    roll = (pos_from_end.values < 5) | (pos_from_start.values < 2)
    doi = d["doi"].where(~roll)
    mu = doi.shift(1).rolling(20, min_periods=12).mean()
    sd = doi.shift(1).rolling(20, min_periods=12).std()
    d["z"] = (doi - mu) / sd
    return d.set_index("day")


# -------------------------------------------------------------- report -- #
def report(name, df):
    if len(df) < 10:
        log("POSGATE", {"name": name, "n": len(df), "note": "too few"})
        return
    half = df["entry_time"].sort_values().iloc[len(df) // 2]
    h1 = stats(df[df["entry_time"] < half]["r"].tolist())
    h2 = stats(df[df["entry_time"] >= half]["r"].tolist())
    s, mc = stats(df["r"].tolist()), monte_carlo(df["r"].tolist())
    log("POSGATE", {"name": name, "n": s["n"], "win%": s["win%"], "avgR": s["avgR"], "totalR": s["totalR"],
                    "PF": s["PF"], "P_loss%": mc.get("prob_loss%"), "DD_p50": mc.get("maxDD_p50"),
                    "h1": h1.get("avgR"), "h2": h2.get("avgR")})


def gates_report(tag, e, with_iv):
    g = [("all trades", e),
         ("has OI data", e[e["opp_day"].notna()]),
         ("opposing unwinding today (< -5%)", e[e["opp_day"] < -5]),
         ("opposing unwinding 1h (< 0)", e[e["opp_1h"] < 0]),
         ("opposing building today (> +5%)", e[e["opp_day"] > 5]),
         ("supporting writing today (> +15%)", e[e["sup_day"] > 15]),
         ("supporting writing 1h (> 0)", e[e["sup_1h"] > 0]),
         ("doc full: opp < -5% AND sup > +15%", e[(e["opp_day"] < -5) & (e["sup_day"] > 15)]),
         ("opp < 0 AND sup > 0 (today)", e[(e["opp_day"] < 0) & (e["sup_day"] > 0)]),
         ("fut OI z(prev) > 1, price agrees", e[(e["fut_zs"] > 1)]),
         ("fut OI z(prev) > 0, price agrees", e[(e["fut_zs"] > 0)]),
         ("positioning score > 0", e[e["pos_score"] > 0]),
         ("positioning score <= 0", e[e["pos_score"] <= 0])]
    if with_iv:
        g += [("IV Percentile 20-80", e[(e["ivp"] >= 20) & (e["ivp"] <= 80)]),
              ("IV Rank 20-80 (live rule)", e[(e["ivr"] >= 20) & (e["ivr"] <= 80)]),
              ("IVP < 50", e[e["ivp"] < 50]), ("IVP >= 50", e[e["ivp"] >= 50]),
              ("score > 0 AND IVP 20-80", e[(e["pos_score"] > 0) & (e["ivp"] >= 20) & (e["ivp"] <= 80)])]
    for name, d in g:
        report(f"{tag} | {name}", d)
    for col, bins in (("opp_day", [-999, -10, -5, 0, 5, 15, 9999]), ("sup_day", [-999, -5, 0, 5, 15, 9999]),
                      ("pos_score", [-99, -0.5, 0, 0.5, 99]), ("fut_zs", [-99, -1, 0, 1, 99])) + \
            ((("ivp", [-1, 20, 40, 60, 80, 101]),) if with_iv else ()):
        if col not in e or e[col].notna().sum() < 10:
            continue
        b = pd.cut(e[col], bins=bins)
        t = e.groupby(b, observed=True)["r"].agg(["count", "mean", "sum"]).round(3)
        log("POSBUCKET", {"set": tag, "col": col, "buckets": {str(i): list(v) for i, v in t.iterrows()}})


def main(argv):
    labels = argv[:2] if len(argv) >= 2 else ["slstart:15m-live", "slstart:1h-live"]
    frames = {}
    for tag, lab, alt in (("15m-live", labels[0], "vixcombo:15m-vix25+tsmom60"),
                          ("1h-live", labels[1], "vixcombo:1h-vix25")):
        df = latest(lab)
        if not len(df):
            df, lab = latest(alt), alt
        df["entry_time"] = pd.to_datetime(df["entry_time"])
        frames[tag] = df
        log("POS", f"{tag}: {len(df)} trades from {lab}")
    allt = pd.concat(frames.values(), ignore_index=True)
    keys = sorted({(r.symbol, r.entry_time.strftime("%Y-%m-%d")) for r in allt.itertuples()})
    syms = sorted({k[0] for k in keys})
    log("POS", f"{len(keys)} symbol-days, {len(syms)} symbols")
    ensure_cache()
    f = Fetcher()
    f.map_ids(syms)

    # ---- 1. strike-level option OI (ATM-2..ATM+2, both sides) ----
    data = {}
    for n, (s, d) in enumerate(keys, 1):
        data[(s, d)] = {side: [to_frame(f.roll(s, d, side, rel)) for rel in RELS] for side in ("CALL", "PUT")}
        if n % 25 == 0:
            log("POS", f"options {n}/{len(keys)} (api {f.dh.calls}, fails {f.fails})")

    # ---- 2. futures OI (Kite, daily) ----
    start = (allt["entry_time"].min() - timedelta(days=60)).date()
    fut = {s: fut_features(d) for s, d in kite_futures(syms, start, date.today()).items()}
    log("POS", f"futures OI for {len(fut)} symbols")

    def enrich(df, iv_hist=None):
        rows = []
        for r in df.itertuples():
            day = r.entry_time.strftime("%Y-%m-%d")
            sides = data.get((r.symbol, day)) or {}
            calls, puts = sides.get("CALL") or [], sides.get("PUT") or []
            o = {}
            atm = calls[2] if len(calls) == 5 else pd.DataFrame()
            if len(atm):
                known = atm[atm["t"] + timedelta(minutes=5) <= r.entry_time]
                if len(known) and pd.notna(known["strike"].iloc[-1]):
                    e_t = known["t"].iloc[-1]
                    k0 = float(known["strike"].iloc[-1])
                    up = calls[3]
                    up_k = up.loc[up["t"] == e_t, "strike"]
                    step = float(up_k.iloc[0]) - k0 if len(up_k) and pd.notna(up_k.iloc[0]) else np.nan
                    first_t = atm["t"].iloc[0]
                    back = known["t"].iloc[max(0, len(known) - 13)]
                    c_oi, p_oi = strike_oi(calls), strike_oi(puts)
                    if step and not math.isnan(step) and step > 0:
                        if r.direction == "LONG":
                            opp, opp_k, sup, sup_k = c_oi, [k0, k0 + step], p_oi, [k0, k0 - step]
                        else:
                            opp, opp_k, sup, sup_k = p_oi, [k0, k0 - step], c_oi, [k0, k0 + step]
                        o["opp_day"] = oi_change(opp, opp_k, e_t, first_t)
                        o["opp_1h"] = oi_change(opp, opp_k, e_t, back)
                        o["sup_day"] = oi_change(sup, sup_k, e_t, first_t)
                        o["sup_1h"] = oi_change(sup, sup_k, e_t, back)
                    iv_now = known["iv"].iloc[-1]
                    if pd.notna(iv_now) and iv_now > 0:
                        o["iv"] = float(iv_now)
            fz = fut.get(r.symbol)
            if fz is not None:
                prev = fz[fz.index < r.entry_time.date()]
                if len(prev) and pd.notna(prev["z"].iloc[-1]):
                    sgn = 1 if r.direction == "LONG" else -1
                    agree = np.sign(prev["dpx"].iloc[-1]) == sgn
                    # long/short build-up in the trade's direction counts; else 0 / negative
                    z = float(prev["z"].iloc[-1])
                    o["fut_zs"] = z if agree else -abs(z)
            if iv_hist is not None and "iv" in o:
                h = iv_hist.get(r.symbol)
                if h is not None:
                    w = h[(h.index < r.entry_time.date()) &
                          (h.index >= (r.entry_time - timedelta(days=90)).date())]
                    if len(w) >= 8:
                        o["ivp"] = float((w < o["iv"]).mean() * 100)
                        lo, hi = float(w.min()), float(w.max())
                        o["ivr"] = float(np.clip((o["iv"] - lo) / (hi - lo) * 100, 0, 100)) if hi > lo else 50.0
            rows.append(o)
        m = pd.DataFrame(rows, index=df.index)
        out = df.copy()
        for col in ("opp_day", "opp_1h", "sup_day", "sup_1h", "iv", "fut_zs", "ivp", "ivr"):
            out[col] = m[col] if col in m else np.nan
        unwind = (-out["opp_day"].clip(-50, 50) / 20).fillna(0)
        writing = (out["sup_day"].clip(-50, 50) / 20).fillna(0)
        fz_ = out["fut_zs"].clip(-3, 3).fillna(0)
        out["pos_score"] = 0.4 * unwind + 0.3 * writing + 0.3 * fz_
        out.loc[out["opp_day"].isna() & out["sup_day"].isna() & out["fut_zs"].isna(), "pos_score"] = np.nan
        return out

    for tag, df in frames.items():
        e = enrich(df)
        log("POS", {"set": tag, "coverage_oi%": round(e["opp_day"].notna().mean() * 100),
                    "coverage_fut%": round(e["fut_zs"].notna().mean() * 100),
                    "median_opp_day": round(float(e["opp_day"].median()), 1),
                    "median_sup_day": round(float(e["sup_day"].median()), 1)})
        gates_report(tag + " [OI]", e, with_iv=False)
    log("POS", "OI PART DONE")

    # ---- 3. IV history for IV Percentile / IV Rank (every 5th session, 60-min close IV) ----
    iv_hist = {}
    first = (allt["entry_time"].min() - timedelta(days=100)).date()
    last = allt["entry_time"].max().date()
    with engine.connect() as c:
        days_all = pd.read_sql(text("SELECT DISTINCT timestamp FROM hist_candles WHERE symbol = 'NIFTY 50' "
                                    "AND timeframe = '1d' ORDER BY timestamp"), c)
    sess = [d for d in pd.to_datetime(days_all["timestamp"]).dt.date if first <= d <= last]
    sample = sess[::5]
    log("POS", f"IV history: {len(syms)} symbols x {len(sample)} sessions")
    for n, s in enumerate(syms, 1):
        vals = {}
        for d in sample:
            p = f.roll(s, d.strftime("%Y-%m-%d"), "CALL", 0, interval="60", fields=("iv",))
            v = [x for x in (p.get("iv") or []) if x]
            if v:
                vals[d] = float(v[-1])
        iv_hist[s] = pd.Series(vals).sort_index()
        if n % 10 == 0:
            log("POS", f"IV history {n}/{len(syms)} (api {f.dh.calls}, fails {f.fails})")
    for tag, df in frames.items():
        e = enrich(df, iv_hist)
        log("POS", {"set": tag, "coverage_ivp%": round(e["ivp"].notna().mean() * 100),
                    "median_ivp": round(float(e["ivp"].median()), 1)})
        gates_report(tag + " [ALL]", e, with_iv=True)
    log("POS", "DONE")


if __name__ == "__main__":
    main(sys.argv[1:])
