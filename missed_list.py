"""Extra / dropped trades of each variant vs a base, from backtest_trades
(latest run per label). Usage: python missed_list.py PRESET BASE_NAME. Lines 'MIS '."""
import json, sys
import pandas as pd
from sqlalchemy import text
from database import engine
p = lambda o: print("MIS " + json.dumps(o, default=str), flush=True)
preset, base = sys.argv[1], sys.argv[2]
with engine.connect() as c:
    df = pd.read_sql(text("SELECT run_id, label, symbol, direction, entry_time, r, exit_reason "
                          "FROM backtest_trades WHERE label LIKE :l"), c, params={"l": preset + ":%"})
if df.empty:
    p({"error": "no trades"}); sys.exit()
latest = df.groupby("label")["run_id"].agg(lambda s: s.iloc[-1])
df = df[df.apply(lambda r: r.run_id == latest[r.label], axis=1)]
df["key"] = df["symbol"] + "|" + df["direction"] + "|" + df["entry_time"].astype(str).str[:16]
keys = {lab: set(g["key"]) for lab, g in df.groupby("label")}
b = preset + ":" + base
for lab, g in df.groupby("label"):
    if lab == b:
        continue
    extra = g[~g["key"].isin(keys[b])].sort_values("entry_time")
    dropped = df[(df.label == b) & ~df["key"].isin(keys[lab])]
    p({"variant": lab, "trades": len(g), "extra": len(extra), "extra_R": round(extra["r"].sum(), 2),
       "extra_win%": round((extra["r"] > 0).mean() * 100, 1) if len(extra) else None,
       "dropped": len(dropped), "dropped_R": round(dropped["r"].sum(), 2)})
    for _, r in extra.iterrows():
        p({"variant": lab, "extra_trade": r.symbol, "dir": r.direction, "entry": str(r.entry_time)[:16],
           "R": round(r.r, 2), "exit": r.exit_reason})
