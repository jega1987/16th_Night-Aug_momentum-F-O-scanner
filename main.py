"""
Entry point.

Startup deliberately does NOT die when the broker login fails: Railway would
health-check the container, get nothing, and restart it forever. Instead the
app comes up, reports the failure on /health and on the dashboard, and retries
the connection in the background.

Every schedule below is IST. Railway containers run on UTC, so the scheduler is
pinned to Asia/Kolkata explicitly.
"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from datetime import time

from clock import IST, MarketClock, _parse_time, now_naive
from config import cfg
from database import init_db
from runtime import (budget, engine, feed, notifier, options, scanner,
                     state, store, universe)

logger = logging.getLogger("main")
scheduler = AsyncIOScheduler(timezone=IST)


# --------------------------------------------------------------------------- #
async def connect_feed() -> bool:
    if state.feed_connected:
        return True

    # A missing variable will still be missing in five minutes. Retrying it on a
    # timer just fills the log with the same line and hides real errors.
    if state.config_error:
        return False

    try:
        await feed.connect()
        state.feed_connected = True
        state.feed_error = None
        state.config_error = None
        logger.info("[Startup] %s feed connected", feed.name)
        return True
    except Exception as exc:
        state.feed_connected = False
        state.feed_error = str(exc)

        if type(exc).__name__ == "CredentialsError":
            state.config_error = str(exc)
            logger.error(
                "\n"
                "  ---------------------------------------------------------------\n"
                "  FEED NOT CONFIGURED - the scanner is idle, not broken.\n"
                "  %s\n"
                "\n"
                "  Set these in Railway (Service -> Variables), then redeploy.\n"
                "  To bring the dashboard up meanwhile, set FEED_MODE=mock.\n"
                "  Retries are suspended until restart; see /health for status.\n"
                "  ---------------------------------------------------------------",
                exc)
        else:
            logger.error("[Startup] Feed connection failed (will retry): %s", exc)
        return False


async def job_scan():
    if not state.feed_connected and not await connect_feed():
        return
    # Fast path: tick-built bars are final at the 5-min mark. Without a
    # healthy stream, wait until Kite has published the bar (REST path).
    healthy = bool(getattr(feed, "stream_healthy", lambda: False)())
    if not healthy:
        wait = max(0, cfg.SCAN_REST_SECOND - now_naive().second)
        if wait:
            await asyncio.sleep(wait)
    if cfg.SCAN_15M_ENABLED:
        try:
            created = await scanner.run_cycle()
            state.last_scan_at = now_naive()
            state.scan_count += 1
            state.last_scan_error = None
            if created:
                logger.info("[Scan] %d new signal(s)", len(created))
        except Exception as exc:
            state.last_scan_error = str(exc)
            logger.exception("[Scan] Cycle failed")
            await notifier.send_error("Scan cycle", str(exc))
    # One Hour track, after the 15m cycle so it never delays it. With
    # SCAN_15M_ENABLED=false (17 Dec 2026) it is the only scan.
    try:
        made = await scanner.run_onehour_cycle()
        if not cfg.SCAN_15M_ENABLED:
            state.last_scan_at = now_naive()
            state.scan_count += 1
            state.last_scan_error = None
        if made:
            logger.info("[1H] %d new One Hour signal(s)", len(made))
    except Exception as exc:
        logger.exception("[1H] One Hour cycle failed")
        if not cfg.SCAN_15M_ENABLED:
            state.last_scan_error = str(exc)
            await notifier.send_error("One Hour scan cycle", str(exc))


async def job_manage_positions():
    try:
        import livestate
        livestate.heartbeat({"feed": state.feed_connected,
                             "stream": bool(getattr(feed, "stream_healthy", lambda: False)())})
    except Exception:
        pass
    if not state.feed_connected or not MarketClock.is_market_open():
        return
    try:
        await engine.manage_open_positions(feed)
    except Exception as exc:
        logger.exception("[Manage] Position update failed: %s", exc)


async def job_snapshots():
    if not state.feed_connected or not MarketClock.is_market_open():
        return
    try:
        await scanner.get_index_snapshots()
    except Exception as exc:
        logger.warning("[Snapshot] %s", exc)


async def job_open_bar_refresh():
    """09:21 / 09:36: exchange 09:15 bar replaces the streamed one (see
    CandleStore.refresh_open_bar)."""
    if not cfg.OPEN_BAR_REFRESH or not state.feed_connected or not MarketClock.is_market_open():
        return
    try:
        out = await store.refresh_open_bar(scanner.symbols(), cfg.TIMEFRAME)
        if out.get("changed"):
            logger.info("[Store] 09:15 bars corrected: %s", out["changed"])
    except Exception:
        logger.exception("[Store] 09:15 bar refresh failed")


async def job_kill_watch():
    """Kill switch pressed on the dashboard: close everything within ~10 s."""
    if not state.feed_connected or not MarketClock.is_market_open():
        return
    try:
        await engine.kill_close_all(feed)
    except Exception:
        logger.exception("[Kill] close-all failed")


async def job_square_off():
    if not state.feed_connected or not MarketClock.is_market_day():
        return
    if cfg.is_positional:
        return      # positions carry overnight; time exits run in the position manager
    closed = await engine.force_square_off(feed, reason="15:20 square-off")
    if closed:
        await notifier.send(f"Squared off {len(closed)} position(s) at the bell.")


async def job_refresh_instruments():
    """
    Reload the Kite instruments dump before the open.

    Futures and option contracts roll with every expiry, and the dump is the
    source for index tokens, lot sizes, expiries and the option chain. Kite
    serves it as one call per exchange, so this is cheap.
    """
    if not state.feed_connected:
        return
    loader = getattr(feed, "_load_instruments", None)
    if not loader:
        return
    try:
        await loader()
        logger.info("[Instruments] Reloaded for the session")
    except Exception as exc:
        logger.error("[Instruments] Reload failed: %s", exc)
        await notifier.send_error("Instrument reload", str(exc))


async def job_build_universe():
    """
    Rebuild the tradable stock list before the open. The F&O list and its
    liquidity both move, so this is derived daily rather than hardcoded.
    """
    if not cfg.EQUITY_ENABLED:
        return
    if not state.feed_connected and not await connect_feed():
        return
    try:
        symbols = await universe.build(force=True)
        state.universe_size = len(symbols)
        logger.info("[Universe] %d stocks selected for today", len(symbols))
    except Exception as exc:
        logger.error("[Universe] Build failed: %s", exc)
        await notifier.send_error("Universe build", str(exc))


async def job_premarket_backfill():
    """
    Load history before the open so the first scan of the day isn't competing
    with live trading for the rate limit.
    """
    if not state.feed_connected and not await connect_feed():
        return
    try:
        # Deep enough for the One Hour track's 1-hour squeeze (~2 weeks of 5m).
        from scanner import ONEHOUR_HISTORY_BARS
        bars = max(cfg.HISTORY_BARS, cfg.SQUEEZE_HISTORY_BARS,
                   ONEHOUR_HISTORY_BARS if cfg.ONEHOUR_ENABLED else 0)
        await store.backfill(scanner.symbols(), cfg.TIMEFRAME, bars)
        store.prune(cfg.CANDLE_RETENTION_DAYS)
        logger.info("[Backfill] %s", store.stats())
    except Exception as exc:
        logger.error("[Backfill] Failed: %s", exc)
    # Pre-market "Ready to break out" list from the previous session's 1-hour
    # candles (18 Dec 2026), so the dashboard shows coiled stocks before 09:15.
    if cfg.READY_LIST and cfg.ONEHOUR_ENABLED:
        try:
            await scanner.run_onehour_cycle(ready_only=True)
        except Exception:
            logger.exception("[1H] Pre-market ready list failed")
    # Live trading: prove the order route (proxy -> registered static IP ->
    # Kite) before the open; on failure live orders stay off for the day.
    import livestate
    if cfg.LIVE_TRADING and livestate.trading_mode() == "live":
        try:
            lt = engine.live()
            if lt:
                await lt.route_check()
        except Exception:
            logger.exception("[Live] route check failed")


async def job_sample_iv():
    """
    IV rank is only meaningful with history behind it, and history only builds
    if we sample on quiet days too - not just when a signal fires.
    """
    if not state.feed_connected or not cfg.OPTIONS_ENABLED or not MarketClock.is_market_open():
        return
    try:
        await options.record_atm_iv_for_universe()
    except Exception as exc:
        logger.warning("[IV] Sampling failed: %s", exc)


async def job_sectors():
    """Refresh the NSE industry map used by the sector cap."""
    try:
        import sectors
        await asyncio.to_thread(sectors.refresh)
    except Exception as exc:
        logger.warning("[Sectors] Refresh failed: %s", exc)


async def job_banlist():
    """NSE F&O ban list for today (banlist.py)."""
    try:
        import banlist
        await asyncio.to_thread(banlist.refresh)
    except Exception as exc:
        logger.warning("[Ban] Refresh failed: %s", exc)


async def job_archive():
    """Daily data archive after the close (archive.py, 17 Dec 2026)."""
    if not cfg.ARCHIVE_ENABLED or cfg.FEED_MODE != "kite" or not MarketClock.is_market_day():
        return
    if not state.feed_connected and not await connect_feed():
        logger.warning("[Archive] Feed not connected - skipped")
        return
    try:
        import archive
        out = await archive.run(feed)
        await notifier.send(f"Data archive {out['day']}: {out['symbols']} symbols, "
                            f"{out['fut_rows']} futures rows, {out['contracts']} option contracts "
                            f"({out['opt_rows']} rows), {out['failed']} failed.")
    except Exception as exc:
        logger.exception("[Archive] Failed")
        await notifier.send_error("Data archive", str(exc))


async def job_retention():
    """Daily housekeeping after the close (see retention.py)."""
    try:
        import retention
        await asyncio.to_thread(retention.purge)
    except Exception as exc:
        logger.warning("[Retention] Failed: %s", exc)


async def job_auto_login():
    """
    Refresh the Kite token via TOTP before the open.

    Enabled only when KITE_AUTO_LOGIN=true. On failure it logs the specific
    step that broke and leaves the manual /kite/login route as the fallback -
    it never crashes the app, because a broken auto-login should degrade to
    "please log in", not take the scanner down.
    """
    if not cfg.KITE_AUTO_LOGIN or cfg.FEED_MODE != "kite":
        return
    try:
        from kite_autologin import auto_login
        await asyncio.to_thread(auto_login)
        state.config_error = None
        state.feed_connected = False       # force a clean reconnect with the new token
        await connect_feed()
        logger.info("[AutoLogin] Token refreshed and feed reconnected")
    except Exception as exc:
        step = getattr(exc, "step", "unknown")
        logger.error("[AutoLogin] Failed at step '%s': %s", step, exc)
        await notifier.send_error("Kite auto-login", f"[{step}] {exc}")


async def job_market_open_alert():
    """
    Once-a-day 'scanner is live' ping to Telegram with the NIFTY 50 /
    BANKNIFTY / SENSEX opening status, fired shortly after the market opens.

    Guarded by a date stamp on state rather than relying on the cron firing
    exactly once - a redeploy or restart around 09:16 IST should not double
    -send it.
    """
    if not cfg.MARKET_OPEN_ALERT or not MarketClock.is_market_day():
        return
    today = now_naive().date().isoformat()
    if state.market_open_alert_date == today:
        return
    if not state.feed_connected and not await connect_feed():
        return
    try:
        snapshots = await scanner.get_index_snapshots()
        radar = None
        try:
            import banlist
            symbols = scanner.symbols()
            banned = sorted(banlist.banned_today()) if cfg.FO_BAN_FILTER else []
            live = [x for x in symbols if x not in set(banned)]
            radar = {"banned": banned, "ban_known": banlist.has_today(),
                     "indices": len([x for x in live if cfg.is_index(x)]),
                     "stocks": len([x for x in live if not cfg.is_index(x)])}
        except Exception as exc:
            logger.warning("[MarketOpen] Radar summary unavailable: %s", exc)
        await notifier.send_market_open(snapshots, radar)
        state.market_open_alert_date = today
    except Exception as exc:
        logger.error("[MarketOpen] Alert failed: %s", exc)
        await notifier.send_error("Market open alert", str(exc))


async def job_manage_stream():
    """
    Own the streaming connection across the session: start it once the market
    opens, restart it if it dies, and shut it down at the close so a dead
    socket isn't left reconnecting all night.
    """
    if not cfg.USE_WEBSOCKET or not state.feed_connected:
        return
    starter = getattr(feed, "start_stream", None)
    if not starter:
        return                      # mock feed - nothing to stream

    if not MarketClock.is_market_open():
        if getattr(feed, "stream", None) and feed.stream.connected:
            feed.stop_stream()
        return

    if feed.stream_healthy():
        return

    if budget.exhausted() and cfg.WS_UNSUBSCRIBE_AT_CAP:
        logger.debug("[WS] Cap reached - not restarting the stream")
        return

    try:
        started = starter(scanner.symbols())
        state.stream_started = bool(started)
        if started:
            logger.info("[WS] Stream up for %d symbol(s)", len(scanner.symbols()))
    except Exception as exc:
        logger.error("[WS] Could not start stream: %s", exc)
        await notifier.send_error("Websocket start", str(exc))


async def job_reconnect():
    """Retries transient failures only - a config error suspends itself."""
    if not state.feed_connected and not state.config_error:
        await connect_feed()


async def job_token_watch():
    """
    A missing Kite token is the one config error a person fixes without a
    restart: signing in at /kite/login (on the web service) stores today's
    token in the database. Look for it every minute and connect as soon as it
    is there. 9 Dec: the token was stored at 08:43 but the worker stayed idle
    until it was restarted at 10:57.
    """
    if state.feed_connected or not state.config_error or cfg.FEED_MODE != "kite":
        return
    if "access token" not in state.config_error.lower():
        return
    try:
        from feed_kite import KiteFeed
        token = await asyncio.to_thread(KiteFeed.load_token)
    except Exception as exc:
        logger.warning("[Kite] Token check failed: %s", exc)
        return
    if not token:
        return
    logger.info("[Kite] Today's token found (manual sign-in) - connecting")
    state.config_error = None
    if await connect_feed():
        await notifier.send("Kite sign-in picked up - scanner connected.")


# --------------------------------------------------------------------------- #
def register_jobs():
    # Scans fire 20s after each 5-minute boundary so the candle has closed and
    # the broker has published it.
    scheduler.add_job(job_scan, CronTrigger(minute="*/5", second=cfg.SCAN_FAST_SECOND, timezone=IST),
                      id="scan", replace_existing=True, max_instances=1, misfire_grace_time=60)
    scheduler.add_job(job_manage_positions, "interval", minutes=1,
                      id="manage", replace_existing=True, max_instances=1, misfire_grace_time=30)
    scheduler.add_job(job_open_bar_refresh, CronTrigger(day_of_week="mon-fri", hour=9,
                                                        minute=cfg.OPEN_BAR_REFRESH_MINUTES, second=5,
                                                        timezone=IST),
                      id="open_bar_refresh", replace_existing=True, max_instances=1, misfire_grace_time=120)
    scheduler.add_job(job_kill_watch, "interval", seconds=10,
                      id="kill_watch", replace_existing=True, max_instances=1, misfire_grace_time=10)
    scheduler.add_job(job_snapshots, "interval", minutes=1,
                      id="snapshots", replace_existing=True, max_instances=1, misfire_grace_time=30)
    scheduler.add_job(job_square_off, CronTrigger(day_of_week="mon-fri", hour=15, minute=20, timezone=IST),
                      id="square_off", replace_existing=True)
    scheduler.add_job(job_refresh_instruments,
                      CronTrigger(day_of_week="mon-fri", hour=8, minute=15, timezone=IST),
                      id="instruments", replace_existing=True)
    if cfg.KITE_AUTO_LOGIN:
        scheduler.add_job(job_auto_login,
                          CronTrigger(day_of_week="mon-fri",
                                      hour=cfg.KITE_AUTO_LOGIN_HOUR,
                                      minute=cfg.KITE_AUTO_LOGIN_MINUTE, timezone=IST),
                          id="autologin", replace_existing=True)
    if cfg.MARKET_OPEN_ALERT:
        # A couple of minutes after the 09:15 open, so the feed has a real
        # first tick rather than yesterday's stale close.
        scheduler.add_job(job_market_open_alert,
                          CronTrigger(day_of_week="mon-fri",
                                      hour=cfg.MARKET_OPEN_ALERT_HOUR,
                                      minute=cfg.MARKET_OPEN_ALERT_MINUTE, timezone=IST),
                          id="market_open_alert", replace_existing=True)
    # Two universe builds. The 08:30 pass ranks on momentum and price (no
    # volume exists yet); the 09:45 pass re-ranks with half an hour of real
    # turnover behind it, which is what the liquidity floor actually needs.
    scheduler.add_job(job_build_universe,
                      CronTrigger(day_of_week="mon-fri", hour=8, minute=30, timezone=IST),
                      id="universe", replace_existing=True)
    scheduler.add_job(job_build_universe,
                      CronTrigger(day_of_week="mon-fri", hour=9, minute=45, timezone=IST),
                      id="universe_refresh", replace_existing=True)
    scheduler.add_job(job_sectors,
                      CronTrigger(day_of_week="mon-fri", hour=8, minute=20, timezone=IST),
                      id="sectors", replace_existing=True)
    scheduler.add_job(job_banlist,
                      CronTrigger(day_of_week="mon-fri", hour="8,9,10,11,12,13,14", minute=15,
                                  timezone=IST),
                      id="banlist", replace_existing=True)
    try:
        _ah, _am = (int(x) for x in cfg.ARCHIVE_TIME.split(":")[:2])
    except Exception:
        _ah, _am = 15, 45
    scheduler.add_job(job_archive,
                      CronTrigger(day_of_week="mon-fri", hour=_ah, minute=_am, timezone=IST),
                      id="archive", replace_existing=True, max_instances=1, misfire_grace_time=1800)
    scheduler.add_job(job_retention,
                      CronTrigger(day_of_week="mon-fri", hour=17, minute=30, timezone=IST),
                      id="retention", replace_existing=True)
    scheduler.add_job(job_premarket_backfill,
                      CronTrigger(day_of_week="mon-fri", hour=8, minute=45, timezone=IST),
                      id="backfill", replace_existing=True)
    scheduler.add_job(job_sample_iv, "interval", minutes=cfg.IV_SAMPLE_MINUTES,
                      id="iv_sample", replace_existing=True, max_instances=1)
    scheduler.add_job(job_manage_stream, "interval", minutes=1,
                      id="stream", replace_existing=True, max_instances=1)
    scheduler.add_job(job_reconnect, "interval", minutes=5,
                      id="reconnect", replace_existing=True, max_instances=1)
    scheduler.add_job(job_token_watch, "interval", minutes=1,
                      id="token_watch", replace_existing=True, max_instances=1)


async def warm_up() -> None:
    """
    Everything slow, moved off the startup path.

    Connecting to Kite pulls four instrument dumps of several MB, and the first
    universe build quotes a few hundred symbols. Doing that inside the lifespan
    blocks uvicorn from accepting requests, so Railway's health check times out,
    the deploy is marked failed, and the *previous* image keeps serving traffic.
    The symptom is not a crash - it is "nothing I upload ever takes effect".

    The web server now binds first and this runs behind it. /health reports
    warmed_up=false while it works.
    """
    try:
        await connect_feed()
        # Only the process that owns the jobs (the worker) manages positions;
        # the web service may sleep and wake at any time and must not.
        if cfg.RUN_SCHEDULER and cfg.TICK_MANAGEMENT and hasattr(feed, "tick_listener"):
            # Ticks arrive on the WebSocket thread; positions live on this loop.
            loop = asyncio.get_running_loop()
            feed.tick_listener = lambda batch: loop.call_soon_threadsafe(engine.on_ticks, batch)
        if cfg.RUN_SCHEDULER and cfg.EARLY_ALERTS and hasattr(feed, "early_listener"):
            loop = asyncio.get_running_loop()
            feed.early_listener = lambda alerts: loop.call_soon_threadsafe(scanner.on_early, alerts)
            if state.feed_connected and MarketClock.is_market_open():
                await engine.manage_open_positions(feed)   # load + track open trades now
        if cfg.RUN_SCHEDULER:
            store.ensure_series()           # SIGNAL_SOURCE changed? drop the other series once
        # Stored token dead and auto-login on? Refresh now rather than waiting
        # for the next scheduled run - the app may have booted mid-session.
        if not state.feed_connected and cfg.KITE_AUTO_LOGIN and cfg.FEED_MODE == "kite":
            logger.info("[Startup] No valid token - attempting auto-login")
            await job_auto_login()
        if cfg.EQUITY_ENABLED and state.feed_connected and not universe.load():
            await job_build_universe()      # cold start - don't wait for tomorrow
        if cfg.SECTOR_MAX_OPEN > 0:
            import sectors
            if not sectors.load():
                await job_sectors()         # first run - no map stored yet
        if cfg.RUN_SCHEDULER and cfg.FO_BAN_FILTER:
            import banlist
            if not banlist.has_today():
                await job_banlist()         # boot after 08:15 - don't trade a banned stock
        if cfg.RUN_SCHEDULER:
            await job_manage_stream()       # boot mid-session: don't wait a minute
        if state.feed_connected and MarketClock.is_market_open():
            await job_market_open_alert()   # boot after the open - don't wait for 09:16
    except Exception as exc:
        state.feed_error = str(exc)
        logger.exception("[Startup] Warm-up failed: %s", exc)
    finally:
        state.warmed_up = True
        logger.info("[Startup] Warm-up complete (feed connected: %s)", state.feed_connected)


@asynccontextmanager
async def lifespan(_app):
    state.started_at = now_naive()
    init_db()

    if cfg.RUN_SCHEDULER:
        register_jobs()
        scheduler.start()
    else:
        logger.info("[Startup] RUN_SCHEDULER=false - web only, a worker owns the jobs")

    # Fire and forget: the health check must never wait on the broker.
    warm = asyncio.create_task(warm_up())
    logger.info("[Startup] %s | feed=%s | timeframe=%s | market=%s",
                "Index Squeeze Scanner", cfg.FEED_MODE, cfg.TIMEFRAME, MarketClock.session_label())
    if cfg.FEED_MODE == "mock":
        logger.warning("[Startup] FEED_MODE=mock - every number on the dashboard is synthetic")
    try:
        yield
    finally:
        warm.cancel()
        if getattr(feed, "stop_stream", None):
            feed.stop_stream()
        if scheduler.running:
            scheduler.shutdown(wait=False)
            logger.info("[Shutdown] Scheduler stopped")


# dashboard.app is imported after runtime so the singletons exist first.
from dashboard import app  # noqa: E402

app.router.lifespan_context = lifespan


async def run_worker() -> None:
    """
    Headless mode: scheduler only, no HTTP server.

    Railway can run this as a second service pointed at the same database, so
    the scanning process carries no web-rendering overhead and a dashboard
    request can never slow a scan. Both processes are safe to run together -
    set RUN_SCHEDULER=false on the web service so jobs fire in exactly one.
    """
    stop_at = _parse_time(cfg.WORKER_STOP_TIME, time(18, 0))
    if cfg.WORKER_AUTO_STOP:
        now = now_naive()
        if not MarketClock.is_market_day(now):
            logger.info("[Worker] %s is not a trading day (weekend or MARKET_HOLIDAYS) "
                        "- exiting without starting", now.date())
            return
        if now.time() >= stop_at:
            logger.info("[Worker] Started at %s, after WORKER_STOP_TIME %s - exiting",
                        now.strftime("%H:%M"), stop_at.strftime("%H:%M"))
            return

    state.started_at = now_naive()
    init_db()
    register_jobs()
    scheduler.start()
    asyncio.create_task(warm_up())      # same reason as the web service
    logger.info("[Worker] Scanning only - no dashboard. Cap %d signals/day",
                cfg.MAX_SIGNALS_PER_DAY)

    # A minimal health server, for two reasons. Railway's healthcheck is
    # configured once in railway.json and applies to every service, so a worker
    # with no HTTP listener fails its check and restart-loops forever. And it
    # makes the scanning process observable - whether it is alive, when it last
    # scanned, how much signal budget is left - without reading logs.
    from fastapi import FastAPI

    health_app = FastAPI(title="Scanner worker", docs_url=None, redoc_url=None)

    @health_app.get("/health")
    async def worker_health():
        return {
            "status": "ok",
            "role": "worker",
            "feed": {"mode": cfg.FEED_MODE, "connected": state.feed_connected,
                     "error": state.feed_error},
            "market": MarketClock.session_label(),
            "scheduler_running": scheduler.running,
            "jobs": [j.id for j in scheduler.get_jobs()],
            "scans": state.scan_count,
            "last_scan_at": state.last_scan_at.isoformat() if state.last_scan_at else None,
            "last_scan_error": state.last_scan_error,
            "budget": budget.check(),
            "universe": state.universe_size,
            "stream": getattr(getattr(feed, "stream", None), "status", lambda: None)(),
            "server_time_ist": now_naive().isoformat(timespec="seconds"),
        }

    server = uvicorn.Server(uvicorn.Config(
        health_app, host="0.0.0.0", port=cfg.PORT, log_level="warning"))

    if cfg.WORKER_AUTO_STOP:
        # A clean exit (code 0) at the stop time. railway.json restarts only
        # ON_FAILURE, so Railway leaves the worker down until the next cron run.
        async def job_auto_stop():
            logger.info("[Worker] WORKER_STOP_TIME %s reached - shutting down for the day",
                        stop_at.strftime("%H:%M"))
            if getattr(feed, "stop_stream", None):
                feed.stop_stream()
            server.should_exit = True

        scheduler.add_job(job_auto_stop,
                          CronTrigger(hour=stop_at.hour, minute=stop_at.minute, timezone=IST),
                          id="auto_stop", replace_existing=True)
        logger.info("[Worker] Auto-stop on - will exit at %s IST", stop_at.strftime("%H:%M"))

    try:
        await server.serve()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        scheduler.shutdown(wait=False)
        logger.info("[Worker] Stopped")


if __name__ == "__main__":
    import sys
    if "--worker" in sys.argv or os.getenv("RUN_MODE", "").lower() == "worker":
        asyncio.run(run_worker())
    else:
        uvicorn.run("main:app", host="0.0.0.0", port=cfg.PORT, log_level=cfg.LOG_LEVEL.lower())
