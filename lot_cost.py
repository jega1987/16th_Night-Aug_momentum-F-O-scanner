"""
One-off report (user 26 Dec 2026): lot size and ATM option cost per lot for
every F&O stock/index, from our own data.

  lot size : latest universe_members row per symbol (fallback: signals qty/lots)
  premium  : last 5-minute close of the ATM CE and PE on the latest archive day
  cost     : premium x lot size (what 1 lot costs to buy)

Prints one "LOT ..." line per symbol plus a "LOTSUM ..." summary.
"""
import os
from sqlalchemy import create_engine, text

url = os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1)
eng = create_engine(url)
with eng.connect() as c:
    lots = {r[0]: (int(r[1] or 0), r[2]) for r in c.execute(text(
        "SELECT DISTINCT ON (symbol) symbol, lot_size, ltp FROM universe_members "
        "ORDER BY symbol, selected_on DESC"))}
    sig_lots = {r[0]: int(r[1]) for r in c.execute(text(
        "SELECT DISTINCT ON (symbol) symbol, (qty / NULLIF(lots, 0)) FROM signals "
        "WHERE lots > 0 AND qty > 0 ORDER BY symbol, timestamp DESC")) if r[1]}
    day = c.execute(text("SELECT max(trade_date) FROM archive_candles WHERE kind IN ('CE','PE')")).scalar()
    rows = c.execute(text(
        "SELECT DISTINCT ON (symbol, kind) symbol, kind, tradingsymbol, strike, expiry, close, oi, volume "
        "FROM archive_candles WHERE trade_date = :d AND kind IN ('CE','PE') AND strike_pos = 0 "
        "ORDER BY symbol, kind, timestamp DESC"), {"d": day}).fetchall()
    fut = {r[0]: r[1] for r in c.execute(text(
        "SELECT DISTINCT ON (symbol) symbol, close FROM archive_candles "
        "WHERE trade_date = :d AND kind = 'FUT' ORDER BY symbol, timestamp DESC"), {"d": day})}

opt = {}
for sym, kind, ts, strike, expiry, close, oi, vol in rows:
    opt.setdefault(sym, {})[kind] = (ts, strike, expiry, close, oi)

print(f"LOTDAY {day}")
costs = []
for sym in sorted(opt):
    lot = (lots.get(sym) or (0, None))[0] or sig_lots.get(sym) or 0
    ce = opt[sym].get("CE")
    pe = opt[sym].get("PE")
    strike = (ce or pe)[1]
    expiry = (ce or pe)[2]
    cep = ce[3] if ce else None
    pep = pe[3] if pe else None
    cc = round(cep * lot) if (cep and lot) else None
    pc = round(pep * lot) if (pep and lot) else None
    if cc:
        costs.append(cc)
    print(f"LOT|{sym}|{lot}|{fut.get(sym) or ''}|{strike:g}|{expiry}|{cep or ''}|{pep or ''}|{cc or ''}|{pc or ''}"
          f"|{int(ce[4] or 0) if ce else ''}|{int(pe[4] or 0) if pe else ''}")
if costs:
    costs.sort()
    n = len(costs)
    print(f"LOTSUM n={n} min={costs[0]} median={costs[n // 2]} p90={costs[int(n * 0.9)]} max={costs[-1]}")
print("LOTDONE")
