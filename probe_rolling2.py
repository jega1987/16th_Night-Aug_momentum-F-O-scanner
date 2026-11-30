"""Second probe: same call through the official dhanhq library, raw responses printed."""
import json

from dhan_data import DhanData

FULL = ["open", "high", "low", "close", "iv", "volume", "strike", "oi", "spot"]


def main():
    dh = DhanData()
    dh.login()
    from dhanhq import dhanhq
    try:
        from dhanhq import DhanContext
        api = dhanhq(DhanContext(dh.client_id, dh.token))
    except Exception:
        api = dhanhq(dh.client_id, dh.token)
    tries = [
        ("13", "OPTIDX", "WEEK", 1, 1, "2025-10-01", "2025-10-15", FULL),
        (13, "OPTIDX", "MONTH", 1, 5, "2025-10-01", "2025-10-15", FULL),
        ("13", "OPTIDX", "MONTH", 1, 60, "2024-03-01", "2024-03-10", ["close", "iv", "oi"]),
        ("2885", "OPTSTK", "MONTH", 1, 5, "2025-10-01", "2025-10-15", FULL),
        (2885, "OPTSTK", "MONTH", 1, 15, "2024-03-01", "2024-03-10", ["close", "iv", "oi"]),
    ]
    for sid, inst, flag, code, iv, fr, to, req in tries:
        r = api.expired_options_data(security_id=sid, exchange_segment="NSE_FNO", instrument_type=inst,
                                     expiry_flag=flag, expiry_code=code, strike="ATM",
                                     drv_option_type="CALL", required_data=req,
                                     from_date=fr, to_date=to, interval=iv)
        d = r.get("data") if isinstance(r, dict) else None
        if isinstance(d, dict) and isinstance(d.get("data"), dict):
            d = d["data"]
        info = {"status": r.get("status"), "remarks": r.get("remarks")} if isinstance(r, dict) else str(r)[:300]
        if isinstance(d, dict):
            ce = d.get("ce") or {}
            info["ce_keys"] = list(ce.keys()) if isinstance(ce, dict) else str(type(ce))
            if isinstance(ce, dict):
                info["sample"] = {k: (v[:3] if isinstance(v, list) else v) for k, v in ce.items()}
                info["n"] = len(ce.get("timestamp") or [])
        print("PROBE2", sid, inst, flag, iv, fr, json.dumps(info, default=str)[:1500], flush=True)
    print("PROBE2 DONE", flush=True)


if __name__ == "__main__":
    main()
