"""Export live signals (closed) since a date with their checks, one JSON per line: 'SIG '."""
import json, sys
from sqlalchemy import text
from database import engine
since = sys.argv[1] if len(sys.argv) > 1 else "2026-11-19"
q = text("""SELECT id, timestamp, symbol, timeframe, direction, asset_class, status, entry, sl, atr14,
                   r_multiple, pnl, opt_pnl, option_blocked, option_iv_rank, option_dte, composite_score,
                   exit_time, factor_breakdown
            FROM signals WHERE timestamp >= :s ORDER BY timestamp""")
keep = ("vol_ratio", "vol_basis", "adx_value", "rsi_value", "oi_change_pct", "squeeze_bars", "coil_bars",
        "squeeze_high", "squeeze_low", "sector_trend", "sector_index", "rsi", "sweep", "structure", "oi", "htf",
        "volume", "adx", "composite", "composite_all", "risk_pct", "sl_basis", "day_open", "bars_since_break",
        "gap_atr", "tsmom", "vix_pct")
with engine.connect() as c:
    for r in c.execute(q, {"s": since}).mappings():
        fb = r["factor_breakdown"] or {}
        if isinstance(fb, str):
            try: fb = json.loads(fb)
            except Exception: fb = {}
        row = {k: r[k] for k in r.keys() if k != "factor_breakdown"}
        row.update({f"f_{k}": fb.get(k) for k in keep if k in fb})
        row["f_keys"] = sorted(fb.keys())[:60]
        print("SIG " + json.dumps(row, default=str), flush=True)
