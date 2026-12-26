"""GLENMARK 24 Dec closing candles, exchange vs live store (user 26 Dec). Lines 'GLN '."""
import json
from sqlalchemy import text
from database import engine
with engine.connect() as c:
    for t in ("hist_candles", "candles"):
        for tf in ("5m", "1d"):
            rows = c.execute(text(f"SELECT timestamp, open, high, low, close, volume FROM {t} WHERE symbol='GLENMARK' "
                                  "AND timeframe=:tf AND timestamp >= '2026-12-24' AND timestamp < '2026-12-25' "
                                  "ORDER BY timestamp"), {"tf": tf}).fetchall()
            for r in rows[-6:]:
                print("GLN " + json.dumps({"table": t, "tf": tf, "bar": str(r[0])[:16], "o": r[1], "h": r[2], "l": r[3],
                                           "c": r[4], "v": r[5]}), flush=True)
    for r in c.execute(text("SELECT timestamp, timeframe, rejection_reason FROM scan_logs WHERE symbol='GLENMARK' "
                            "AND timestamp >= '2026-12-24 15:00' AND timestamp < '2026-12-25' ORDER BY timestamp")).fetchall():
        print("GLN " + json.dumps({"scan": str(r[0])[:19], "tf": r[1], "reason": (r[2] or "")[:120]}), flush=True)
