"""
Web layer: one HTML page plus a small JSON API.

The dashboard is read-only apart from /api/scan-now and the timeframe toggle.
Set DASHBOARD_TOKEN to keep a public Railway URL private.
"""
import logging
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import (HTMLResponse, JSONResponse, PlainTextResponse,
                               RedirectResponse, Response)
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

import analytics
from clock import MarketClock, now_naive, today_start
from config import ONE_HOUR_TF, cfg
from database import IndexSnapshot, ScanLog, Signal, get_db, not_one_hour
from runtime import budget, engine, feed, scanner, state, store, universe

logger = logging.getLogger(__name__)

app = FastAPI(title="Index Squeeze Scanner", docs_url="/docs", redoc_url=None)
templates = Jinja2Templates(directory="templates")


def _expiry_label(expiry=None, hint=None) -> str:
    """'2026-11-23' -> '23 Nov · 28d left'. Falls back to the date at the end
    of the option hint ('JUBLFOOD 400 CE 2026-11-23') for older rows."""
    from datetime import date as _date
    raw = (str(expiry)[:10] if expiry else "") or ""
    if not raw and hint:
        tail = str(hint).split()[-1]
        raw = tail if len(tail) == 10 and tail[4] == "-" else ""
    try:
        d = _date.fromisoformat(raw)
    except ValueError:
        return ""
    days = (d - now_naive().date()).days
    left = "expired" if days < 0 else ("expires today" if days == 0 else f"{days}d left")
    return f"{d.day} {d.strftime('%b')} · {left}"


templates.env.filters["expiry_label"] = lambda sig: _expiry_label(
    getattr(sig, "option_expiry", None) if not isinstance(sig, dict) else sig.get("expiry"),
    getattr(sig, "option_hint", None) if not isinstance(sig, dict) else sig.get("option_hint"))


def _option_now(sig):
    from pnl_report import option_now
    return option_now(sig)


templates.env.filters["option_now"] = _option_now


def _status_label(status):
    from database import STATUS_LABELS
    return STATUS_LABELS.get(status or "", status or "")


templates.env.filters["status_label"] = _status_label


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """
    Last resort. The per-section handling inside dashboard() is meant to catch
    everything expected to go wrong, but this exists so that if something
    outside that - a template error, a dependency failure - still slips
    through, the person sees a plain diagnostic instead of Starlette's bare
    "Internal Server Error" with no indication of what to check next.
    """
    logger.exception("[Dashboard] Unhandled error on %s %s", request.method, request.url.path)
    return HTMLResponse(
        f"<pre style='background:#11151b;color:#e4e8ec;padding:20px;"
        f"font-family:ui-monospace,monospace;white-space:pre-wrap'>"
        f"Something failed rendering this page.\n\n"
        f"{type(exc).__name__}: {exc}\n\n"
        f"Check Railway's Deploy Logs for the full traceback, or try /health "
        f"to confirm the app itself is still running.</pre>",
        status_code=500)

OPEN_STATES = ("OPEN", "RUNNING")
from database import CLOSED_STATUSES as CLOSED_STATES  # noqa: E402


def _parse_symbol_filter(raw: Optional[str]) -> list:
    """'hindalco, nifty 50' -> ['HINDALCO', 'NIFTY 50']. Blank/None -> []."""
    if not raw:
        return []
    return [s.strip().upper() for s in raw.split(",") if s.strip()]


# job_snapshots runs every 60s while the market is open (main.py). Missing a
# couple of cycles in a row - not just one - is what actually indicates the
# feed has stopped updating rather than one slow request.
STALE_SNAPSHOT_SECONDS = 150


def require_token(request: Request, token: Optional[str] = Query(default=None)):
    """No-op when DASHBOARD_TOKEN is unset. Otherwise accepts ?token=,
    an X-Dashboard-Token header, or a cookie set on first successful visit."""
    if not cfg.DASHBOARD_TOKEN:
        return True
    supplied = token or request.headers.get("x-dashboard-token") or request.cookies.get("dash_token")
    if supplied != cfg.DASHBOARD_TOKEN:
        raise HTTPException(status_code=401, detail="Add ?token=... to the URL to view this dashboard")
    return True


# Second tab: the Nifty/BNF fixed points bot (other Railway project) on /fixed.
import fixed_points  # noqa: E402

app.include_router(fixed_points.build_router(require_token))
templates.env.globals["fixed_points_on"] = fixed_points.enabled()
import option_squeeze  # noqa: E402
app.include_router(option_squeeze.build_router(require_token))
templates.env.globals["option_squeeze_on"] = option_squeeze.enabled()


# --------------------------------------------------------------------------- #
@app.get("/health")
async def health(db: Session = Depends(get_db)):
    """Railway health check. Reports degraded rather than failing so a broker
    outage doesn't put the service into a restart loop."""
    try:
        signals_today = (db.query(Signal).filter(Signal.timestamp >= today_start(),
                                                 not_one_hour()).count())
        db_ok = True
    except Exception as exc:
        signals_today, db_ok = 0, False
        logger.error("[Health] DB check failed: %s", exc)

    return JSONResponse({
        "status": "ok" if db_ok else "degraded",
        "feed": {"mode": cfg.FEED_MODE, "connected": state.feed_connected,
                 "error": state.feed_error},
        "warmed_up": state.warmed_up,
        "config": {"ok": not state.config_error,
                   "error": state.config_error,
                   "missing": cfg.missing_credentials(),
                   "database": "postgres" if cfg.DATABASE_URL else "sqlite (ephemeral)"},
        "market": MarketClock.session_label(),
        "timeframe": cfg.TIMEFRAME,
        "scans": state.scan_count,
        "last_scan_at": state.last_scan_at.isoformat() if state.last_scan_at else None,
        "last_scan_error": state.last_scan_error,
        "signals_today": signals_today,
        "candle_store": store.stats(),
        "budget": budget.check(),
        "universe": {"size": state.universe_size, "symbols": len(universe.load())},
        "stream": getattr(getattr(feed, "stream", None), "status", lambda: None)(),
        "server_time_ist": now_naive().isoformat(timespec="seconds"),
    })


@app.get("/")
async def dashboard(request: Request,
                    tf: str = Query(default=None),
                    symbol: Optional[str] = Query(default=None,
                        description="Comma-separated symbols to filter the scan log by, e.g. 'NIFTY 50,BANKNIFTY'"),
                    token: Optional[str] = Query(default=None),
                    db: Session = Depends(get_db),
                    _=Depends(require_token)):
    """
    Every data source below is wrapped individually. The dashboard is a
    read-only status page - if the equity universe query fails while indices
    are fine, or a background job left one row malformed, the person looking
    at this page needs to see everything else that DID work, not a blank
    Internal Server Error with no way to tell what broke.
    """
    tf = tf if tf in ("5m", "15m", ONE_HOUR_TF) else cfg.TIMEFRAME
    if not cfg.SCAN_15M_ENABLED:
        tf = ONE_HOUR_TF          # One Hour only (17 Dec 2026)
    render_error: Optional[str] = None

    def safe(label: str, fn, default):
        nonlocal render_error
        try:
            return fn()
        except Exception as exc:
            logger.error("[Dashboard] %s failed: %s", label, exc)
            if render_error is None:
                render_error = f"{label}: {exc}"
            return default

    def load_snapshots():
        out = {}
        for symbol in cfg.INDICES:
            snap = (db.query(IndexSnapshot)
                      .filter(IndexSnapshot.symbol == symbol)
                      .order_by(IndexSnapshot.timestamp.desc())
                      .first())
            if snap:
                out[symbol] = snap
        return out

    def load_squeeze_state():
        out = {}
        for symbol in cfg.INDICES:
            row = (db.query(ScanLog)
                     .filter(ScanLog.symbol == symbol, ScanLog.timeframe == tf)
                     .order_by(ScanLog.timestamp.desc())
                     .first())
            if row:
                out[symbol] = row
        return out

    snapshots = safe("index snapshots", load_snapshots, {})
    now_ts = now_naive()
    stale_symbols = {
        sym for sym, snap in snapshots.items()
        if snap.timestamp and (now_ts - snap.timestamp).total_seconds() > STALE_SNAPSHOT_SECONDS
        and MarketClock.is_market_open()
    }
    squeeze_state = safe("squeeze state", load_squeeze_state, {})
    today_signals = safe(
        "today's signals",
        lambda: (db.query(Signal)
                   .filter(Signal.timeframe == tf, Signal.timestamp >= today_start())
                   .all()),
        [])
    def load_recent():
        q = db.query(Signal).filter(Signal.timeframe == tf)
        if tf == ONE_HOUR_TF:
            # Last two trading days (today and the one before), plus any trade
            # still open from earlier (17 Dec 2026).
            from sqlalchemy import or_
            cutoff = _prev_market_day_start()
            if cfg.dashboard_since() is not None:
                cutoff = max(cutoff, cfg.dashboard_since())
            return (q.filter(or_(Signal.timestamp >= cutoff, Signal.status.in_(list(OPEN_STATES))))
                     .order_by(Signal.timestamp.desc()).limit(60).all())
        return q.order_by(Signal.timestamp.desc()).limit(15).all()

    recent = safe("recent signals", load_recent, [])
    ready = safe("ready list", _ready_list, None) if tf == ONE_HOUR_TF else None
    symbols_filter = _parse_symbol_filter(symbol)

    def load_logs():
        q = db.query(ScanLog).filter(ScanLog.timeframe == tf)
        if symbols_filter:
            q = q.filter(ScanLog.symbol.in_(symbols_filter))
        return q.order_by(ScanLog.timestamp.desc()).limit(40).all()

    logs = safe("scan log", load_logs, [])
    budget_status = safe("signal budget", budget.check,
                         {"used": 0, "cap": cfg.MAX_SIGNALS_PER_DAY,
                          "remaining": cfg.MAX_SIGNALS_PER_DAY, "exhausted": False})
    if tf == ONE_HOUR_TF:
        # One Hour track has its own daily cap (ONEHOUR_MAX_PER_DAY, 0 = same as 15m).
        cap1h = cfg.ONEHOUR_MAX_PER_DAY or cfg.MAX_SIGNALS_PER_DAY
        used1h = len(today_signals)
        budget_status = {"used": used1h, "cap": cap1h, "remaining": max(0, cap1h - used1h),
                         "exhausted": used1h >= cap1h}
    watchlist_size = safe("watchlist size", lambda: len(scanner.symbols()), len(cfg.INDICES))

    closed = [s for s in today_signals if s.status in CLOSED_STATES]
    wins = [s for s in closed if (s.pnl or 0) > 0]

    ctx = {
        "timeframe": tf,
        "one_hour": tf == ONE_HOUR_TF,
        "indices": cfg.INDICES,
        "snapshots": snapshots,
        "squeeze_state": squeeze_state,
        "min_squeeze_bars": cfg.MIN_SQUEEZE_BARS,
        "session": MarketClock.session_label(),
        "feed_mode": cfg.FEED_MODE,
        "feed_connected": state.feed_connected,
        "config_error": state.config_error,
        "broker": cfg.FEED_MODE,
        "missing_vars": cfg.missing_credentials(),
        "last_scan": state.last_scan_at.strftime("%H:%M:%S") if state.last_scan_at else "not yet",
        "budget": budget_status,
        "live": _live_status(),
        "fo_ban": _ban_list(),
        "watchlist_size": watchlist_size,
        "total_signals": len(today_signals),
        "open_signals": len([s for s in today_signals if s.status in OPEN_STATES]),
        "win_rate": round(len(wins) / len(closed) * 100, 1) if closed else 0.0,
        "total_pnl": round(sum(s.pnl or 0 for s in closed), 2),
        "recent_signals": recent,
        "ready": ready,
        "only_one_hour": not cfg.SCAN_15M_ENABLED,
        "scan_logs": logs,
        "scan_symbol_filter": symbol or "",
        "stale_symbols": stale_symbols,
        "now": now_naive().strftime("%d %b %Y, %H:%M IST"),
        "token": token or "",
        "render_error": render_error,
    }
    page = templates.TemplateResponse(request, "index.html", ctx)
    if cfg.DASHBOARD_TOKEN and token == cfg.DASHBOARD_TOKEN:
        page.set_cookie("dash_token", token, httponly=True, samesite="lax", max_age=86400)
    return page


# --------------------------------------------------------------------------- #
@app.get("/api/signals")
async def api_signals(tf: str = Query(default=None), limit: int = Query(default=50, le=200),
                      db: Session = Depends(get_db), _=Depends(require_token)):
    tf = tf if tf in ("5m", "15m", ONE_HOUR_TF) else cfg.TIMEFRAME
    q = db.query(Signal).filter(Signal.timeframe == tf)
    if cfg.dashboard_since() is not None:
        q = q.filter(Signal.timestamp >= cfg.dashboard_since())
    rows = q.order_by(Signal.timestamp.desc()).limit(limit).all()
    return [{
        "id": r.id, "time": r.timestamp.strftime("%d-%m %H:%M") if r.timestamp else None,
        "symbol": r.symbol, "direction": r.direction, "entry": r.entry,
        "sl": r.sl, "trail_sl": r.trail_sl, "tp1": r.tp1, "tp2": r.tp2, "tp3": r.tp3,
        "qty": r.qty, "lots": r.lots, "status": r.status, "pnl": r.pnl,
        "r_multiple": r.r_multiple, "score": r.composite_score,
        "option_hint": r.option_hint, "factors": r.factor_breakdown,
    } for r in rows]


@app.get("/api/equity")
async def api_equity(tf: str = Query(default=None), db: Session = Depends(get_db),
                     _=Depends(require_token)):
    tf = tf if tf in ("5m", "15m", ONE_HOUR_TF) else cfg.TIMEFRAME
    q = db.query(Signal).filter(Signal.timeframe == tf, Signal.status.in_(CLOSED_STATES))
    if cfg.dashboard_since() is not None:
        q = q.filter(Signal.timestamp >= cfg.dashboard_since())
    rows = q.order_by(Signal.timestamp).all()
    curve, running = [], 0.0
    for r in rows:
        running += r.pnl or 0
        curve.append({"time": r.timestamp.strftime("%d-%m %H:%M"), "pnl": round(running, 2)})
    return curve


def _early_alerts(limit: int = 60) -> list:
    """Today's early (tick-level) breakout alerts, newest first."""
    try:
        from database import session_scope
        from clock import today_start
        with session_scope() as db:
            rows = (db.query(ScanLog)
                      .filter(ScanLog.timestamp >= today_start(),
                              ScanLog.rejection_reason.like("EARLY %"))
                      .order_by(ScanLog.timestamp.desc()).limit(limit).all())
            return [{"time": r.timestamp.strftime("%H:%M:%S"), "symbol": r.symbol,
                     "side": "CALL" if (r.rejection_reason or "").startswith("EARLY CALL") else "PUT",
                     "price": r.close,
                     "level": (r.factors or {}).get("level") if isinstance(r.factors, dict) else None,
                     "text": r.rejection_reason} for r in rows]
    except Exception:
        return []


def _ban_list() -> list:
    try:
        import banlist
        return sorted(banlist.banned_today())
    except Exception:
        return []


def _prev_market_day_start():
    """Start of the trading day before today (weekends / holidays skipped)."""
    from datetime import timedelta
    day = today_start() - timedelta(days=1)
    for _ in range(10):
        if MarketClock.is_market_day(day.replace(hour=12)):
            return day
        day -= timedelta(days=1)
    return today_start() - timedelta(days=1)


def _ready_list():
    """'Ready to break out' list the worker publishes each One Hour scan."""
    try:
        import livestate
        data = livestate.get_ready_list()
    except Exception:
        data = None
    if not data:
        return None
    try:
        from datetime import datetime
        data["at_label"] = datetime.fromisoformat(data["at"]).strftime("%d-%m %H:%M")
    except Exception:
        data["at_label"] = str(data.get("at", ""))[:16]
    # 26 Dec 2026 (user): a watchlist ranked by distance to the break level
    # (<0.25%: 90% broke, 86% on that side; >1%: 62% / 59%, 4-24 Dec), top
    # READY_TOP shown, the rest behind "show all".
    rows = list(data.get("rows") or [])
    rows.sort(key=lambda r: (r.get("dist_pct") if r.get("dist_pct") is not None else 99,
                             -(r.get("score") or 0)))
    for r in rows:
        d = r.get("dist_pct")
        r["near"] = ("very close" if d is not None and d < 0.25 else
                     "close" if d is not None and d < 0.5 else None)
    data["rows"] = rows
    data["top"] = rows[:READY_TOP]
    data["more"] = rows[READY_TOP:]
    data["near_count"] = sum(1 for r in rows if r["near"])
    return data


READY_TOP = 15


def _live_status() -> dict:
    try:
        import livestate
        return livestate.status()
    except Exception:
        return {"redis": False}


BROKER_NAMES = {"kite": "Kite", "mock": "Mock"}


def _bb_feed_status() -> dict:
    """
    Which broker feeds the F&O / Index BB scanner, and whether it is connected.
    With a separate worker (RUN_SCHEDULER=false here) the worker's Redis
    heartbeat is the truth - this web process may hold its own connection, but
    the worker is the one scanning. Without Redis, fall back to this process.
    """
    mode = cfg.FEED_MODE
    broker = BROKER_NAMES.get(mode, mode.title() or "?")
    if mode == "mock":
        return {"broker": broker, "state": "idle", "text": "Mock feed · synthetic prices", "detail": ""}
    market_open = MarketClock.is_market_open()
    live = _live_status()
    if cfg.RUN_SCHEDULER or not live.get("redis"):
        ok = bool(state.feed_connected)
        detail = state.feed_error or state.config_error or ""
        if ok:
            return {"broker": broker, "state": "ok", "text": f"{broker} · connected", "detail": detail}
        return {"broker": broker, "state": "down" if market_open else "idle",
                "text": f"{broker} · not connected", "detail": detail}
    w = live.get("worker")
    if not w:                                   # heartbeat expires 90 s after the worker stops
        return {"broker": broker, "state": "down" if market_open else "idle",
                "text": f"{broker} · worker off" + ("" if market_open else " (market closed)"),
                "detail": "no worker heartbeat in the last 90 s"}
    # the scan heartbeat carries no 'feed' key, but a scan only runs on a connected feed
    ok = bool(w.get("feed", True))
    seen = str(w.get("at", ""))[11:19]
    stream = w.get("stream")
    bits = [f"worker seen {seen}" if seen else "",
            "live stream" if stream else ("REST polling" if stream is False else "")]
    return {"broker": broker, "state": "ok" if ok else "down",
            "text": f"{broker} · {'connected' if ok else 'not connected'}",
            "detail": " · ".join(b for b in bits if b)}


@app.get("/api/feed")
async def api_feed(which: str = Query(default="bb"), _=Depends(require_token)):
    """Broker feed behind the open tab: 'bb' (this scanner), 'fixed' (the Nifty/BNF bot) or
    'squeeze' (the option squeeze bot)."""
    try:
        if which == "fixed":
            return JSONResponse(await fixed_points.feed_status(), headers={"Cache-Control": "no-store"})
        if which == "squeeze":
            return JSONResponse(await option_squeeze.feed_status(), headers={"Cache-Control": "no-store"})
        return JSONResponse(_bb_feed_status(), headers={"Cache-Control": "no-store"})
    except Exception as exc:
        logger.exception("[Feed] status failed")
        return JSONResponse({"broker": "?", "state": "down", "text": "feed status unavailable",
                             "detail": str(exc)}, status_code=500)


@app.get("/api/live")
async def api_live(_=Depends(require_token)):
    """Redis live state: worker heartbeat, last scan, open positions, recent events."""
    import livestate
    return {"status": livestate.status(), "positions": livestate.positions(),
            "events": livestate.recent_events(50)}


@app.post("/api/mode")
async def api_mode(mode: str = Query(...), request: Request = None, _=Depends(require_token)):
    """
    Live / Shadow toggle (user 26 Dec 2026). Live = real Zerodha orders for new
    One Hour signals; Shadow = paper only. Switching to Live needs the
    X-Filter-Pin header (FILTER_ADMIN_PIN); switching to Shadow never does.
    Live positions already open keep being managed until they exit.
    """
    import hmac
    import livestate
    mode = (mode or "").lower()
    if mode not in ("live", "shadow"):
        raise HTTPException(status_code=400, detail="mode must be live or shadow")
    if mode == "live":
        if not cfg.LIVE_TRADING:
            raise HTTPException(status_code=403, detail="Live trading is switched off on the server (LIVE_TRADING=false)")
        if not cfg.FILTER_ADMIN_PIN:
            raise HTTPException(status_code=403, detail="Set FILTER_ADMIN_PIN on the web service to allow Live")
        pin = (request.headers.get("x-filter-pin") if request else "") or ""
        if not hmac.compare_digest(pin, cfg.FILTER_ADMIN_PIN):
            raise HTTPException(status_code=401, detail="Wrong PIN")
    if not livestate.set_trading_mode(mode, who="dashboard"):
        raise HTTPException(status_code=503, detail="Redis unavailable - mode not changed")
    return {"ok": True, "mode": mode}


@app.post("/api/kill")
async def api_kill(on: bool = Query(...), request: Request = None, _=Depends(require_token)):
    """Kill switch: on=true stops new signals and closes every open trade
    (paper and live) within ~10 s; on=false resumes new signals."""
    import livestate
    ok = livestate.set_kill_switch(on, who="dashboard")
    if not ok:
        raise HTTPException(status_code=503, detail="Redis unavailable - kill switch not changed")
    return {"ok": True, "kill_switch": on}


@app.get("/api/filters")
async def api_filters(_=Depends(require_token)):
    """Hard-filter switches per track (filter_toggles)."""
    import filter_toggles
    v = filter_toggles.view()
    v["editable"] = bool(cfg.FILTER_ADMIN_PIN)
    return v


@app.post("/api/filters")
async def api_filters_set(track: str = Query(...), name: str = Query(...),
                          on: Optional[str] = Query(default=None), request: Request = None,
                          _=Depends(require_token)):
    """Flip one switch (on=true/false), reset it (on=default) or reset a track (name=*).
    Needs the X-Filter-Pin header to match FILTER_ADMIN_PIN."""
    import hmac
    import filter_toggles
    if not cfg.FILTER_ADMIN_PIN:
        raise HTTPException(status_code=403, detail="Switches are view-only: set FILTER_ADMIN_PIN on the web service")
    pin = (request.headers.get("x-filter-pin") if request else "") or ""
    if not hmac.compare_digest(pin, cfg.FILTER_ADMIN_PIN):
        raise HTTPException(status_code=401, detail="Wrong PIN")
    value = None if on in (None, "", "default") else on.lower() in ("1", "true", "on", "yes")
    try:
        ok = filter_toggles.set_toggle(track, name, value, who="dashboard")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not ok:
        raise HTTPException(status_code=503, detail="Redis unavailable - switch not changed")
    v = filter_toggles.view()
    v["editable"] = True
    return v


@app.get("/api/stats")
async def api_stats(tf: str = Query(default=None), _=Depends(require_token)):
    return engine.daily_stats(tf if tf in ("5m", "15m", ONE_HOUR_TF) else cfg.TIMEFRAME)


@app.get("/api/scan-now")
async def api_scan_now(force: bool = Query(default=True), _=Depends(require_token)):
    """Run a scan immediately, ignoring the market-hours gate by default."""
    try:
        if cfg.SCAN_15M_ENABLED:
            created = await scanner.run_cycle(force=force)
        else:
            created = await scanner.run_onehour_cycle()
        state.last_scan_at = now_naive()
        state.scan_count += 1
        return {"ok": True, "signals_created": len(created),
                "signals": [{"id": c["id"], "symbol": c["symbol"], "direction": c["direction"],
                             "entry": c["entry"], "score": c["composite_score"]} for c in created]}
    except Exception as exc:
        logger.exception("[API] Manual scan failed")
        state.last_scan_error = str(exc)
        raise HTTPException(status_code=502, detail=f"Scan failed: {exc}")


@app.get("/api/switch-timeframe")
async def api_switch_timeframe(tf: str = Query(...), _=Depends(require_token)):
    if tf not in ("5m", "15m"):
        raise HTTPException(status_code=400, detail="Timeframe must be 5m or 15m")
    cfg.set_timeframe(tf)
    return {"ok": True, "timeframe": cfg.TIMEFRAME, "bar_minutes": cfg.BAR_MINUTES}


@app.get("/api/square-off")
async def api_square_off(_=Depends(require_token)):
    closed = await engine.force_square_off(feed, reason="Manual square-off")
    return {"ok": True, "closed": len(closed)}


@app.get("/performance")
async def performance_page(request: Request,
                           days: int = Query(default=30, ge=1, le=730),
                           tf: str = Query(default=None),
                           token: Optional[str] = Query(default=None),
                           _=Depends(require_token)):
    tf = tf if tf in ("5m", "15m", ONE_HOUR_TF) else (cfg.TIMEFRAME if cfg.SCAN_15M_ENABLED else ONE_HOUR_TF)
    report = analytics.full_report(days, tf)
    ctx = {
        "timeframe": tf, "days": days, "token": token or "",
        "now": now_naive().strftime("%d %b %Y, %H:%M IST"),
        **report,
    }
    return templates.TemplateResponse(request, "performance.html", ctx)


def _pnl_filter(period, date_from, date_to, group, symbol, asset, side, result, exit, basis,
                strategy=None, index="all"):
    import pnl_report
    if not strategy:
        strategy = "15m" if cfg.SCAN_15M_ENABLED else "1h"
    return pnl_report.PnlFilter(period=period, date_from=date_from or None, date_to=date_to or None,
                                group=group, symbol=symbol or "", asset=asset, side=side,
                                result=result, exit=exit, basis=basis, strategy=strategy,
                                index=index or "all")


async def _pnl_data(f):
    """P&L report for the chosen strategy: this scanner's signals, or the Nifty/BNF fixed points
    bot's trades (fetched from that bot, see fixed_points.pnl_view)."""
    import pnl_report
    if f.strategy == "fixed":
        payload, err = await fixed_points.fetch_trades()
        state, _ = await fixed_points.fetch_state()
        return fixed_points.pnl_view(f, payload, state, err)
    return pnl_report.build(f)


@app.get("/pnl")
async def pnl_page(request: Request,
                   period: str = Query(default="month"), date_from: Optional[str] = Query(default=None),
                   date_to: Optional[str] = Query(default=None), group: str = Query(default="day"),
                   symbol: Optional[str] = Query(default=None), asset: str = Query(default="all"),
                   side: str = Query(default="all"), result: str = Query(default="all"),
                   exit: str = Query(default="all"), basis: str = Query(default="option"),
                   strategy: str = Query(default=None), index: str = Query(default="all"),
                   token: Optional[str] = Query(default=None), _=Depends(require_token)):
    """Signals and P&L with date range, grouping and filters - for the BB scanner (15 min / one
    hour) or, from the strategy dropdown, the Nifty/BNF fixed points bot."""
    f = _pnl_filter(period, date_from, date_to, group, symbol, asset, side, result, exit, basis, strategy, index)
    data = await _pnl_data(f)
    ctx = {"token": token or "", "now": now_naive().strftime("%d %b %Y, %H:%M IST"),
           "f": data["filter"], "summary": data["summary"], "chart": data["chart"],
           "rows": data["rows"], "session": MarketClock.session_label()}
    return templates.TemplateResponse(request, "pnl.html", ctx)


@app.get("/controls")
async def controls_page(request: Request, token: Optional[str] = Query(default=None),
                        _=Depends(require_token)):
    """Controls tab: hard-filter switches, one column per strategy (30 Nov 2026)."""
    ctx = {"token": token or "", "now": now_naive().strftime("%d %b %Y, %H:%M IST")}
    return templates.TemplateResponse(request, "controls.html", ctx)


@app.get("/watch")
async def watch_page(request: Request, days: int = Query(default=60, ge=1, le=365),
                     token: Optional[str] = Query(default=None), _=Depends(require_token)):
    """Watch-only setups (never traded) and how they would have done.
    Removed from the dashboard 17 Dec 2026 (user): the page now redirects to
    the main page; the stored watch_signals rows are kept."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/" + (f"?token={token}" if token else ""), status_code=307)
    import watch
    try:
        watch.update_outcomes()
    except Exception as exc:
        logger.warning("[Watch] Outcome update failed: %s", exc)
    data = watch.report(days)
    ctx = {"token": token or "", "now": now_naive().strftime("%d %b %Y, %H:%M IST"),
           "summary": data["summary"], "rows": data["rows"], "days": days,
           "enabled": watch.enabled(), "width": cfg.WATCH_BOX_WIDTH_ATR,
           "min_bars": cfg.MIN_SQUEEZE_BARS, "hold": cfg.POS_MAX_HOLD_DAYS}
    return templates.TemplateResponse(request, "watch.html", ctx)


@app.get("/api/pnl")
async def api_pnl(period: str = Query(default="month"), date_from: Optional[str] = Query(default=None),
                  date_to: Optional[str] = Query(default=None), group: str = Query(default="day"),
                  symbol: Optional[str] = Query(default=None), asset: str = Query(default="all"),
                  side: str = Query(default="all"), result: str = Query(default="all"),
                  exit: str = Query(default="all"), basis: str = Query(default="option"),
                   strategy: str = Query(default=None), index: str = Query(default="all"),
                  _=Depends(require_token)):
    f = _pnl_filter(period, date_from, date_to, group, symbol, asset, side, result, exit, basis, strategy, index)
    data = await _pnl_data(f)
    return {"filter": {k: v for k, v in vars(data["filter"]).items()},
            "summary": data["summary"], "chart": data["chart"], "signals": data["rows"]}


@app.get("/api/performance")
async def api_performance(days: int = Query(default=30, ge=1, le=730),
                          tf: str = Query(default=None), _=Depends(require_token)):
    return analytics.full_report(days, tf if tf in ("5m", "15m", ONE_HOUR_TF) else cfg.TIMEFRAME)


@app.get("/api/equity-curve")
async def api_equity_curve(days: int = Query(default=30, ge=1, le=730),
                           tf: str = Query(default=None), _=Depends(require_token)):
    return analytics.equity_curve(days, tf if tf in ("5m", "15m", ONE_HOUR_TF) else cfg.TIMEFRAME)


@app.get("/api/export.csv")
async def api_export(days: int = Query(default=365, ge=1, le=3650),
                     tf: str = Query(default=None), _=Depends(require_token)):
    """The whole ledger, for analysis outside this app."""
    tf = tf if tf in ("5m", "15m", ONE_HOUR_TF) else cfg.TIMEFRAME
    csv_text = analytics.to_csv(days, tf)
    stamp = now_naive().strftime("%Y%m%d")
    return Response(
        content=csv_text, media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="signals_{tf}_{stamp}.csv"'})


# --------------------------------------------------------------------------- #
# Kite session. Access tokens expire every morning and can only be minted via a
# browser redirect, so these two routes turn the daily refresh into one click.
# --------------------------------------------------------------------------- #
@app.get("/kite/login")
async def kite_login(_=Depends(require_token)):
    if cfg.FEED_MODE != "kite":
        raise HTTPException(status_code=400, detail=f"FEED_MODE is '{cfg.FEED_MODE}', not kite")
    from feed_kite import KiteFeed
    url = KiteFeed.login_url()
    if not url:
        raise HTTPException(status_code=500,
                            detail="kiteconnect is not installed, or KITE_API_KEY is unset")
    return RedirectResponse(url)


@app.get("/kite/callback")
async def kite_callback(request_token: str = Query(default=None),
                        status: str = Query(default=None)):
    """
    Kite redirects here after login. This route is deliberately NOT behind
    DASHBOARD_TOKEN - Kite controls the redirect and cannot add a custom query
    parameter. The request_token is single-use and short-lived, and is useless
    without the API secret, which never leaves the server.
    """
    if status == "error" or not request_token:
        return HTMLResponse(_page("Login failed",
                                  "Kite did not return a request token. Check that the "
                                  "redirect URL registered on the Kite developer console "
                                  "exactly matches this address."), status_code=400)
    try:
        from feed_kite import KiteFeed
        data = KiteFeed.exchange_request_token(request_token)
        state.config_error = None
        state.feed_connected = False          # force a clean reconnect with the new token
        ok = await _reconnect_now()
        who = data.get("user_name") or data.get("user_id") or "your account"
        body = (f"Signed in as <b>{who}</b>. The token is stored and valid until "
                f"tomorrow morning.<br><br>"
                f"Feed reconnected: <b>{'yes' if ok else 'not yet - see /health'}</b>")
        return HTMLResponse(_page("Kite connected", body))
    except Exception as exc:
        logger.exception("[Kite] Token exchange failed")
        return HTMLResponse(_page("Token exchange failed", str(exc)), status_code=502)


@app.get("/kite/status")
async def kite_status(_=Depends(require_token)):
    from feed_kite import KiteFeed
    token = KiteFeed.load_token()
    return {
        "broker": cfg.FEED_MODE,
        "token_present": bool(token),
        "connected": state.feed_connected,
        "error": state.feed_error,
        "login_url": "/kite/login",
    }


async def _reconnect_now() -> bool:
    try:
        await feed.connect()
        state.feed_connected = True
        state.feed_error = None
        return True
    except Exception as exc:
        state.feed_error = str(exc)
        logger.error("[Kite] Reconnect after login failed: %s", exc)
        return False


def _page(title: str, body: str) -> str:
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>body{{background:#11151b;color:#e4e8ec;font:14px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;
display:flex;min-height:100vh;align-items:center;justify-content:center;padding:24px;margin:0}}
.card{{border:1px solid #2b3540;border-radius:3px;padding:26px 30px;max-width:520px;background:#171d25}}
h1{{font-size:15px;letter-spacing:.02em;margin:0 0 12px}}a{{color:#6aa8ff}}code{{color:#e0a53c}}</style>
</head><body><div class="card"><h1>{title}</h1><p>{body}</p>
<p><a href="/">Back to the dashboard</a></p></div></body></html>"""


@app.get("/api/universe")
async def api_universe(limit: int = Query(default=200, le=500), _=Depends(require_token)):
    return {"selected": universe.detail(limit), "drop_reasons": universe.last_reason}


@app.get("/api/budget")
async def api_budget(_=Depends(require_token)):
    return budget.check()


@app.get("/api/logs")
async def api_logs(tf: str = Query(default=None),
                   symbol: Optional[str] = Query(default=None,
                       description="Comma-separated symbols, e.g. 'NIFTY 50,BANKNIFTY,HINDALCO'"),
                   limit: int = Query(default=50, le=300),
                   db: Session = Depends(get_db), _=Depends(require_token)):
    tf = tf if tf in ("5m", "15m", ONE_HOUR_TF) else cfg.TIMEFRAME
    symbols_filter = _parse_symbol_filter(symbol)
    q = db.query(ScanLog).filter(ScanLog.timeframe == tf)
    if symbols_filter:
        q = q.filter(ScanLog.symbol.in_(symbols_filter))
    rows = q.order_by(ScanLog.timestamp.desc()).limit(limit).all()
    return [{
        "time": r.timestamp.strftime("%H:%M:%S") if r.timestamp else None,
        "symbol": r.symbol, "in_squeeze": r.in_squeeze, "squeeze_bars": r.squeeze_bars,
        "bars_since_fire": r.bars_since_fire, "close": r.close, "adx": r.adx_value,
        "rsi": r.rsi_value, "vol_ratio": r.vol_ratio, "oi_change_pct": r.oi_change_pct,
        "score": r.composite_score, "passed": r.passed, "reason": r.rejection_reason,
        # Per-factor breakdown (direction/squeeze/volume/adx/rsi/structure/
        # sweep/oi/htf/composite/composite_all), 0-1 each. None on rows logged
        # before this field existed.
        "factors": r.factors,
    } for r in rows]
