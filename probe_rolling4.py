"""Fourth probe: wider spelling grid for /charts/rollingoption (raw errors)."""
import json
from dhan_data import DhanData, DhanError

dh = DhanData()
dh.login()
base = {"exchangeSegment": "NSE_FNO", "securityId": 13, "instrument": "OPTIDX", "expiryFlag": "WEEK",
        "expiryCode": 1, "strike": "ATM", "drvOptionType": "CALL",
        "requiredData": ["open", "high", "low", "close", "volume"], "fromDate": "2025-01-01",
        "toDate": "2025-01-02", "interval": "1"}
FULL = ["open", "high", "low", "close", "volume", "iv", "oi", "spot", "strike"]
variants = [
    ("base", {}),
    ("iv+oi 1d", {"requiredData": FULL}),
    ("iv only", {"requiredData": ["close", "iv"]}),
    ("oi only", {"requiredData": ["close", "oi"]}),
    ("5m 1d", {"interval": "5"}),
    ("5m 5d", {"interval": "5", "toDate": "2025-01-06"}),
    ("5m 10d", {"interval": "5", "toDate": "2025-01-11"}),
    ("5m 30d", {"interval": "5", "toDate": "2025-01-31"}),
    ("5m 2025-10 1d", {"interval": "5", "fromDate": "2025-10-06", "toDate": "2025-10-07"}),
    ("5m 2026-10 1d", {"interval": "5", "fromDate": "2026-10-06", "toDate": "2026-10-07"}),
    ("2024-06 1d", {"fromDate": "2024-06-03", "toDate": "2024-06-04"}),
    ("RELIANCE 1d", {"securityId": 2885, "instrument": "OPTSTK", "expiryFlag": "MONTH", "fromDate": "2025-06-02", "toDate": "2025-06-03"}),
    ("RELIANCE 1d full", {"securityId": 2885, "instrument": "OPTSTK", "expiryFlag": "MONTH", "fromDate": "2025-06-02", "toDate": "2025-06-03", "requiredData": FULL, "interval": "5"}),
    ("RELIANCE 2026-10 5m", {"securityId": 2885, "instrument": "OPTSTK", "expiryFlag": "MONTH", "fromDate": "2026-10-06", "toDate": "2026-10-07", "requiredData": FULL, "interval": "5"}),
    ("SBIN 2026-06 5m 10d", {"securityId": 3045, "instrument": "OPTSTK", "expiryFlag": "MONTH", "fromDate": "2026-06-01", "toDate": "2026-06-11", "requiredData": FULL, "interval": "5"}),
]
for name, ch in variants:
    body = dict(base, **ch)
    try:
        d = dh._call("POST", "/charts/rollingoption", body, retries=1)
        dd = (d or {}).get("data") or {}
        ce = dd.get("ce") if isinstance(dd, dict) else None
        n = len((ce or {}).get("timestamp") or []) if isinstance(ce, dict) else None
        smp = {k: (v[:2] if isinstance(v, list) else v) for k, v in (ce or {}).items()} if isinstance(ce, dict) else None
        print("PROBE4 OK", name, "rows", n, json.dumps(smp, default=str)[:600], flush=True)
    except DhanError as e:
        print("PROBE4 FAIL", name, e.code, str(e)[:160], flush=True)
print("PROBE4 DONE", flush=True)
