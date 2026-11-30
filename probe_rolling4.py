"""Fourth probe: wider spelling grid for /charts/rollingoption (raw errors)."""
import json
from dhan_data import DhanData, DhanError

dh = DhanData()
dh.login()
base = {"exchangeSegment": "NSE_FNO", "securityId": 13, "instrument": "OPTIDX", "expiryFlag": "WEEK",
        "expiryCode": 1, "strike": "ATM", "drvOptionType": "CALL",
        "requiredData": ["open", "high", "low", "close", "volume"], "fromDate": "2025-01-01",
        "toDate": "2025-01-02", "interval": "1"}
variants = [
    ("base", {}),
    ("int interval", {"interval": 1}),
    ("str sid", {"securityId": "13"}),
    ("dt with time", {"fromDate": "2025-01-01 09:15:00", "toDate": "2025-01-01 15:30:00"}),
    ("MONTH", {"expiryFlag": "MONTH"}),
    ("code2", {"expiryCode": 2}),
    ("drv CE", {"drvOptionType": "CE"}),
    ("strike ATM+1", {"strike": "ATM+1"}),
    ("no volume", {"requiredData": ["open", "high", "low", "close"]}),
    ("IDX seg", {"exchangeSegment": "IDX_I"}),
    ("BANKNIFTY", {"securityId": 25, "expiryFlag": "MONTH"}),
    ("2023", {"fromDate": "2023-06-01", "toDate": "2023-06-10"}),
    ("RELIANCE", {"securityId": 2885, "instrument": "OPTSTK", "expiryFlag": "MONTH", "fromDate": "2025-06-02", "toDate": "2025-06-10"}),
]
for name, ch in variants:
    body = dict(base, **ch)
    try:
        d = dh._call("POST", "/charts/rollingoption", body, retries=1)
        dd = (d or {}).get("data") or {}
        ce = dd.get("ce") if isinstance(dd, dict) else None
        n = len((ce or {}).get("timestamp") or []) if isinstance(ce, dict) else None
        print("PROBE4 OK", name, "rows", n, json.dumps(d, default=str)[:300], flush=True)
    except DhanError as e:
        print("PROBE4 FAIL", name, e.code, str(e)[:160], flush=True)
print("PROBE4 DONE", flush=True)
