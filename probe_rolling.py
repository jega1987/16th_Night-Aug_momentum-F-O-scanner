"""Find a working request for Dhan /charts/rollingoption (expired options, IV + OI).

    python probe_rolling.py

Tries a small grid of parameter spellings for a stock (RELIANCE, OPTSTK) and an
index (NIFTY, OPTIDX) and prints PROBE lines: which worked, the response keys
and the first values. Never prints credentials.
"""
import itertools
import json

from dhan_data import DhanData, DhanError

FIELDS = ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"]


def summary(data):
    d = data.get("data") if isinstance(data, dict) else None
    if not isinstance(d, dict):
        return {"top_keys": list(data.keys()) if isinstance(data, dict) else str(type(data))}
    out = {"data_keys": list(d.keys())}
    for side in ("ce", "pe"):
        s = d.get(side)
        if isinstance(s, dict):
            ts = s.get("timestamp") or []
            out[side] = {k: (v[:3] if isinstance(v, list) else v) for k, v in s.items()}
            out[side + "_n"] = len(ts)
    return out


def main():
    dh = DhanData()
    dh.login()
    m = dh.instrument_map(["RELIANCE", "SBIN"])
    print("PROBE map", json.dumps({k: v for k, v in m.items()}), flush=True)
    cases = []
    base = {"exchangeSegment": "NSE_FNO", "strike": "ATM", "drvOptionType": "CALL",
            "expiryFlag": "MONTH", "expiryCode": 1}
    full = ["open", "high", "low", "close", "volume", "iv", "oi", "spot"]
    for sym, sid, inst, iv, fr, to, req in [
        ("NIFTY", 13, "OPTIDX", "1", "2021-08-01", "2021-09-01", full),
        ("NIFTY", 13, "OPTIDX", "5", "2025-10-01", "2025-10-31", full),
        ("NIFTY", 13, "OPTIDX", "5", "2026-10-01", "2026-10-31", full),
        ("NIFTY", 13, "OPTIDX", "5", "2026-11-01", "2026-11-20", full),
        ("NIFTY", 13, "OPTIDX", "5", "2025-10-01", "2025-10-31", ["close", "iv", "oi", "spot"]),
        ("RELIANCE", 2885, "OPTSTK", "5", "2025-10-01", "2025-10-31", full),
        ("RELIANCE", 2885, "OPTSTK", "15", "2024-01-01", "2024-01-31", full),
        ("RELIANCE", 2885, "OPTSTK", "5", "2026-10-01", "2026-10-31", full),
        ("SBIN", 3045, "OPTSTK", "5", "2026-06-01", "2026-06-30", full),
    ]:
        cases.append((sym, dict(base, securityId=sid, instrument=inst, interval=iv,
                                requiredData=req, fromDate=fr, toDate=to)))
    worked = 0
    for sym, body in cases:
        short = {k: body[k] for k in ("securityId", "interval", "fromDate", "toDate")}
        try:
            data = dh._call("POST", "/charts/rollingoption", body, retries=2)
            print("PROBE OK", sym, json.dumps(short), json.dumps(summary(data), default=str)[:1500], flush=True)
            worked += 1
        except DhanError as exc:
            print("PROBE FAIL", sym, json.dumps(short), str(exc)[:200], flush=True)
    print("PROBE DONE worked=%d" % worked, flush=True)


if __name__ == "__main__":
    main()
