"""Third probe: is the account entitled to Dhan option data? (expiry list, option chain)."""
import json
from dhan_data import DhanData, DhanError

dh = DhanData()
dh.login()
for path, body in [("/optionchain/expirylist", {"UnderlyingScrip": 13, "UnderlyingSeg": "IDX_I"}),
                   ("/optionchain/expirylist", {"UnderlyingScrip": 2885, "UnderlyingSeg": "NSE_EQ"})]:
    try:
        d = dh._call("POST", path, body, retries=1)
        print("PROBE3 OK", path, json.dumps(d, default=str)[:400], flush=True)
    except DhanError as e:
        print("PROBE3 FAIL", path, e.code, str(e)[:300], flush=True)
try:
    p = dh._call("GET", "/profile", None, retries=1)
    keep = {k: p.get(k) for k in ("dataPlan", "dataValidity", "activeSegment", "tokenValidity")} if isinstance(p, dict) else str(p)[:200]
    print("PROBE3 profile", json.dumps(keep, default=str), flush=True)
except DhanError as e:
    print("PROBE3 profile FAIL", str(e)[:200], flush=True)
print("PROBE3 DONE", flush=True)
