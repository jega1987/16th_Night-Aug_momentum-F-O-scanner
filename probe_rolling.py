"""Find a working request for Dhan /charts/rollingoption (expired options, IV + OI).

    python probe_rolling.py

Tries a small grid of parameter spellings for a stock (RELIANCE, OPTSTK) and an
index (NIFTY, OPTIDX) and prints PROBE lines: which worked, the response keys
and the first values. Never prints credentials.
"""
import itertools
import json

from dhan_data import DhanClient, DhanError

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
    dh = DhanClient()
    dh.login()
    m = dh.instrument_map(["RELIANCE", "SBIN"])
    print("PROBE map", json.dumps({k: v for k, v in m.items()}), flush=True)
    cases = []
    for sym in ("RELIANCE", "SBIN"):
        sid = m.get(sym, ("", "", ""))[0]
        for sid_t, flag, code, iv in itertools.product((int, str), ("MONTH", "M"), (1, 0), ("5", 5)):
            cases.append((sym, {"exchangeSegment": "NSE_FNO", "interval": iv,
                                "securityId": sid_t(sid) if sid else sid, "instrument": "OPTSTK",
                                "expiryFlag": flag, "expiryCode": code, "strike": "ATM",
                                "drvOptionType": "CALL", "requiredData": FIELDS,
                                "fromDate": "2026-10-01", "toDate": "2026-10-20"}))
    for flag, code in (("WEEK", 1), ("MONTH", 1)):
        cases.append(("NIFTY", {"exchangeSegment": "NSE_FNO", "interval": "5", "securityId": 13,
                                "instrument": "OPTIDX", "expiryFlag": flag, "expiryCode": code,
                                "strike": "ATM", "drvOptionType": "CALL", "requiredData": FIELDS,
                                "fromDate": "2026-10-01", "toDate": "2026-10-20"}))
    worked = 0
    for sym, body in cases:
        short = {k: body[k] for k in ("securityId", "expiryFlag", "expiryCode", "interval")}
        try:
            data = dh._call("POST", "/charts/rollingoption", body, retries=2)
            print("PROBE OK", sym, json.dumps(short), json.dumps(summary(data), default=str)[:1500], flush=True)
            worked += 1
            if worked >= 4:
                break
        except DhanError as exc:
            print("PROBE FAIL", sym, json.dumps(short), str(exc)[:200], flush=True)
    print("PROBE DONE worked=%d" % worked, flush=True)


if __name__ == "__main__":
    main()
