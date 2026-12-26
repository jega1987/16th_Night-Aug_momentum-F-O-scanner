"""Ready list as of the last One Hour scan in scan_logs (user 26 Dec 2026). Lines 'RNOW '."""
import json
import re

from sqlalchemy import text

from database import engine

RX = re.compile(r"Close ([\d.]+) inside squeeze range ([\d.]+)-([\d.]+)")
with engine.connect() as c:
    last = c.execute(text("SELECT max(timestamp) FROM scan_logs WHERE timeframe='1h'")).scalar()
    rows = c.execute(text(
        "SELECT symbol, timestamp, rejection_reason, close FROM scan_logs WHERE timeframe='1h' "
        "AND timestamp >= :a AND rejection_reason LIKE '%%inside squeeze range%%' ORDER BY timestamp"),
        {"a": last.replace(second=0, microsecond=0) - __import__("datetime").timedelta(minutes=4)}).mappings().all()
out = {}
for r in rows:
    m = RX.search(r["rejection_reason"] or "")
    if not m:
        continue
    close, lo, hi = float(m.group(1)), float(m.group(2)), float(m.group(3))
    up, dn = (hi - close) / close * 100, (close - lo) / close * 100
    side, dist = ("LONG", up) if up <= dn else ("SHORT", dn)
    out[r["symbol"]] = {"sym": r["symbol"], "close": close, "lo": lo, "hi": hi, "side": side,
                        "break_at": hi if side == "LONG" else lo, "dist_pct": round(max(dist, 0), 2),
                        "box_pct": round((hi - lo) / close * 100, 2)}
L = sorted(out.values(), key=lambda x: x["dist_pct"])
print("RNOW " + json.dumps({"last_scan": str(last), "count": len(L),
                            "within_0.25": sum(1 for x in L if x["dist_pct"] < 0.25),
                            "within_0.5": sum(1 for x in L if x["dist_pct"] < 0.5)}), flush=True)
for x in L:
    print("RNOW " + json.dumps(x), flush=True)
