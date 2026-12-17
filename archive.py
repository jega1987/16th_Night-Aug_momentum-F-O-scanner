"""
Daily data archive (17 Dec 2026, user request).

Brokers keep too little history for honest backtests: Kite drops expired
option contracts, and our backtest has no open-interest history (it scores OI
a neutral 0.5). After the close this saves, for every F&O stock and index:

  FUT     today's 5-minute candles of the near-month future, with OI
  CE/PE   today's 5-minute candles of the ATM option and one strike either
          side, for the expiry the scanner would trade (OPTION_MIN_DTE)

into archive_candles (never purged). After about 3 months this is enough to
backtest the OI score and real option P&L on our own data.

Runs from the worker at ARCHIVE_TIME (default 15:45) on market days; also by
hand:  python archive.py [--day YYYY-MM-DD] [--limit N] [--dry-run]
"""
import asyncio
import logging
import sys
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

from clock import now_naive
from config import cfg
from database import ArchiveCandle, session_scope

logger = logging.getLogger(__name__)


def _as_date(v) -> Optional[date]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return datetime.strptime(str(v)[:10], "%Y-%m-%d").date()
    except Exception:
        return None


def _trade_expiry(expiries: List[Dict], day: date) -> Optional[date]:
    """Same rule as the option layer in positional mode: first expiry with at
    least OPTION_MIN_DTE days left, else the furthest listed."""
    live = sorted(e["date"] for e in expiries if e.get("date") and e["date"] >= day)
    if not live:
        return None
    if cfg.OPTION_MIN_DTE > 0:
        far = [d for d in live if (d - day).days >= cfg.OPTION_MIN_DTE]
        return far[0] if far else live[-1]
    return live[0]


def _atm_strikes(strikes: List[float], price: float, width: int) -> List[tuple]:
    """[(strike, pos)] for the ATM strike and `width` strikes either side."""
    if not strikes or not price:
        return []
    strikes = sorted(strikes)
    i = min(range(len(strikes)), key=lambda k: abs(strikes[k] - price))
    out = []
    for pos in range(-width, width + 1):
        j = i + pos
        if 0 <= j < len(strikes):
            out.append((strikes[j], pos))
    return out


async def _candles(feed, token: int, day: date) -> List[Dict]:
    start = datetime.combine(day, datetime.min.time()).replace(hour=9, minute=0)
    end = datetime.combine(day, datetime.min.time()).replace(hour=15, minute=35)
    rows = await feed._call(
        lambda: feed.kite.historical_data(token, start, end, "5minute", oi=True),
        f"archive candles {token}")
    return rows or []


def _save(rows: List[Dict], meta: Dict, day: date) -> int:
    if not rows:
        return 0
    with session_scope() as db:
        # Re-running a day replaces it, so a partial first run can be repaired.
        (db.query(ArchiveCandle)
           .filter(ArchiveCandle.token == meta["token"], ArchiveCandle.trade_date == day)
           .delete(synchronize_session=False))
        for r in rows:
            ts = r.get("date")
            if isinstance(ts, datetime) and ts.tzinfo is not None:
                ts = ts.replace(tzinfo=None)
            db.add(ArchiveCandle(trade_date=day, timestamp=ts,
                                 open=r.get("open"), high=r.get("high"), low=r.get("low"),
                                 close=r.get("close"), volume=r.get("volume"), oi=r.get("oi"),
                                 **meta))
    return len(rows)


async def run(feed, day: date = None, limit: int = 0, dry_run: bool = False) -> Dict:
    """Archive one trading day. Returns counts; never raises for one symbol."""
    day = day or now_naive().date()
    if not getattr(feed, "kite", None):
        raise RuntimeError("archive needs the Kite feed")
    from feed_kite import INDEX_LOOKUP
    try:
        stocks = [s["symbol"] for s in await feed.get_fno_stocks()]
    except Exception as exc:
        logger.warning("[Archive] F&O list unavailable (%s) - using the scanner universe", exc)
        stocks = []
    symbols = [s for s in cfg.INDICES if s in INDEX_LOOKUP] + sorted(set(stocks))
    if limit:
        symbols = symbols[:limit]
    width = max(0, cfg.ARCHIVE_STRIKES_EACH_SIDE)
    out = {"day": str(day), "symbols": len(symbols), "fut_rows": 0, "opt_rows": 0,
           "contracts": 0, "failed": 0}
    for n, sym in enumerate(symbols, 1):
        try:
            fut = feed._instrument(sym, True)
            ftoken = int(fut["instrument_token"])
            frows = await _candles(feed, ftoken, day)
            price = float(frows[-1]["close"]) if frows else None
            if not dry_run:
                out["fut_rows"] += _save(frows, {
                    "kind": "FUT", "symbol": sym, "tradingsymbol": fut.get("tradingsymbol"),
                    "token": ftoken, "expiry": _as_date(fut.get("expiry")),
                    "strike": None, "strike_pos": None}, day)
            # ATM from the cash / index close (option strikes are set on spot).
            try:
                spot = await feed.get_historical(sym, "5m", 5, use_futures=False)
                if spot is not None and len(spot):
                    price = float(spot["close"].iloc[-1])
            except Exception:
                pass
            if not price:
                continue
            expiry = _trade_expiry(await feed.get_expiries(sym), day)
            if not expiry:
                continue
            for opt_type in ("CE", "PE"):
                strikes = await feed.get_strikes(sym, {"date": expiry}, opt_type)
                for strike, pos in _atm_strikes(strikes, price, width):
                    row = feed._option_contract(sym, expiry, int(round(strike)), opt_type) \
                        if float(strike).is_integer() else None
                    if row is None:
                        row = _find_contract(feed, sym, expiry, strike, opt_type)
                    if row is None:
                        continue
                    token = int(row["instrument_token"])
                    orows = await _candles(feed, token, day)
                    out["contracts"] += 1
                    if not dry_run:
                        out["opt_rows"] += _save(orows, {
                            "kind": opt_type, "symbol": sym,
                            "tradingsymbol": row.get("tradingsymbol"), "token": token,
                            "expiry": expiry, "strike": float(strike), "strike_pos": pos}, day)
        except Exception as exc:
            out["failed"] += 1
            logger.warning("[Archive] %s skipped: %s", sym, exc)
        if n % 25 == 0:
            logger.info("[Archive] %d/%d symbols - %s", n, len(symbols), out)
    logger.info("[Archive] done %s", out)
    return out


def _find_contract(feed, sym, expiry, strike, opt_type):
    """Option row for a non-integer strike (some stocks list x.5 strikes)."""
    from feed_kite import INDEX_LOOKUP
    root = INDEX_LOOKUP.get(sym, {}).get("root", sym).upper()
    for exchange in ("NFO", "BFO"):
        for row in feed._instruments.get(exchange, []):
            if (str(row.get("instrument_type", "")).upper() == opt_type
                    and str(row.get("name", "")).upper() == root
                    and _as_date(row.get("expiry")) == expiry
                    and abs(float(row.get("strike") or 0) - float(strike)) < 0.01):
                return row
    return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args = sys.argv[1:]
    day = None
    if "--day" in args:
        day = datetime.strptime(args[args.index("--day") + 1], "%Y-%m-%d").date()
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else 0

    async def _main():
        from database import init_db
        from feed_kite import KiteFeed
        init_db()
        feed = KiteFeed()
        if not await feed.connect():
            raise SystemExit("Kite not connected")
        print(await run(feed, day=day, limit=limit, dry_run="--dry-run" in args))
    asyncio.run(_main())
