"""
Scan orchestration: pull candles, score them, log every decision, and hand the
survivors to the signal engine.

Every rejection is written to scan_logs. When the scanner goes quiet for a day
that log is the only way to tell "no setups" apart from "broken feed".
"""
import asyncio
import contextlib
import logging
import numpy as np
import pandas as pd
from datetime import timedelta
from typing import Dict, List, Optional

from clock import MarketClock, now_naive, today_start
from config import ONE_HOUR_TF, cfg
from database import not_one_hour

# 5-minute bars loaded for the One Hour track (~14 sessions -> ~95 hourly bars).
ONEHOUR_HISTORY_BARS = 1050


@contextlib.contextmanager
def one_hour_rules():
    """
    Settings that differ for the One Hour track, applied only around its
    (synchronous) checks:
      - same-day squeeze rule off: 1-hour coils always span sessions (7 Nov);
      - coil memory ONEHOUR_COIL_MEMORY_BARS (7 = ~1 session after the squeeze
        ends, not 26 hours = ~4 days) and enough 5m bars replayed to see every
        break inside it - stops stale coils like SONACOMS 9 Nov (C2, 14 Nov);
      - RSI exhaustion cap off unless ONEHOUR_RSI_CAP (18 Nov, RSI backtest).
    """
    changes = {"REQUIRE_INTRADAY_SQUEEZE": False,
               "COIL_MEMORY_BARS": cfg.ONEHOUR_COIL_MEMORY_BARS or cfg.COIL_MEMORY_BARS,
               "FIRST_BREAK_FULL_MEMORY": True}
    if not cfg.ONEHOUR_RSI_CAP:
        changes["RSI_EXHAUSTION_FILTER"] = False   # RSI cap off for One Hour (18 Nov)
    saved = {k: getattr(cfg, k, None) for k in changes}
    try:
        for k, v in changes.items():
            setattr(cfg, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(cfg, k, v)
import watch
import filter_toggles
from database import IndexSnapshot, OISnapshot, ScanLog, Signal, session_scope
from feed_base import MarketFeed
from feed_ws import _floor_to_bar
from filters import FilterEngine
from candle_store import session_only
from indicators import atr, bars_since, compression_setups, daily_change_pct

logger = logging.getLogger(__name__)


class IndexScanner:
    def __init__(self, feed: MarketFeed, engine=None, store=None,
                 budget=None, universe=None):
        self.feed = feed
        self.engine = engine
        self.store = store
        self.budget = budget
        self.universe = universe
        self.filters = FilterEngine(cfg)
        from regime import RegimeGate
        self.regime = RegimeGate(feed)
        self.last_scan_at = None
        self.last_error: Optional[str] = None
        self._armed: Dict[str, tuple] = {}
        self.notifier = getattr(engine, "notifier", None)
        # Scan speed (3 Nov 2026): during a scan, scan-log rows are collected
        # here and written in one batch at the end instead of one database
        # round trip per stock; the opening-volume baseline is cached per
        # stock / slot / day (it only uses earlier sessions).
        self._log_buf: Optional[list] = None
        self._baseline_cache: Dict = {}
        self.last_scan_timing: Dict = {}

    # ------------------------------------------------------------------ #
    def symbols(self) -> List[str]:
        """Indices always, plus today's ranked equity universe."""
        out = list(cfg.INDICES)
        if cfg.EQUITY_ENABLED and self.universe:
            out += [s for s in self.universe.load() if s not in out]
        return out

    async def scan_all(self, timeframe: str = None, force: bool = False) -> List[Dict]:
        tf = timeframe or cfg.TIMEFRAME

        if cfg.SCAN_ONLY_MARKET_HOURS and not force and not MarketClock.can_take_new_signals():
            logger.debug("[Scanner] Outside the signal window (%s) - skipping",
                         MarketClock.session_label())
            return []

        # Nothing left to act on - don't spend the API budget looking.
        if self.budget and self.budget.exhausted():
            logger.debug("[Scanner] Daily cap reached - scan skipped")
            return []

        watchlist = self.symbols()
        # F&O ban: no new positions allowed, so don't scan those stocks at all.
        try:
            import banlist
            banned = [s for s in watchlist if banlist.is_banned(s)]
        except Exception:
            banned = []
        if banned:
            watchlist = [s for s in watchlist if s not in banned]
            for sym in banned:
                self._log_scan(sym, tf, {}, passed=False, reason="In F&O ban period - no new positions")
            if not getattr(self, "_ban_logged", None) == (now_naive().date(), tuple(sorted(banned))):
                self._ban_logged = (now_naive().date(), tuple(sorted(banned)))
                logger.info("[Ban] Not scanning %d stock(s) in F&O ban: %s", len(banned),
                            ", ".join(sorted(banned)))
        import time as _t
        t0 = _t.monotonic()
        calls0 = getattr(self.store, "api_calls_made", 0) if self.store else 0
        self._log_buf = []
        if self.store and hasattr(self.store, "defer_writes"):
            self.store.defer_writes(True)
        try:
            tasks = [self._scan_symbol(sym, tf) for sym in watchlist]
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            t_compute = _t.monotonic() - t0
        finally:
            t1 = _t.monotonic()
            buf, self._log_buf = self._log_buf, None
            flushed = 0
            if self.store and hasattr(self.store, "defer_writes"):
                try:
                    flushed = await asyncio.to_thread(self.store.flush)
                except Exception as exc:
                    logger.error("[Scanner] Candle flush failed: %s", exc)
                self.store.defer_writes(False)
            if buf:
                await asyncio.to_thread(self._write_scan_logs, buf)
            t_db = _t.monotonic() - t1
        self.last_scan_secs = round(_t.monotonic() - t0, 1)
        self.last_scan_rest = (getattr(self.store, "api_calls_made", 0) if self.store else 0) - calls0
        self.last_scan_timing = {"compute": round(t_compute, 1), "db": round(t_db, 1),
                                 "logs": len(buf or []), "bars_written": flushed}

        results = []
        for symbol, outcome in zip(watchlist, outcomes):
            if isinstance(outcome, Exception):
                self.last_error = f"{symbol}: {outcome}"
                logger.error("[Scanner] %s failed: %s", symbol, outcome)
                self._log_scan(symbol, tf, {}, passed=False, reason=f"ERROR: {outcome}")
            elif outcome:
                results.append(outcome)

        if cfg.EARLY_ALERTS and hasattr(self.feed, "arm_early"):
            try:
                self.feed.arm_early(self._armed)
            except Exception as exc:
                logger.debug("[Scanner] Early-alert arming failed: %s", exc)
        self.last_scan_at = now_naive()
        healthy = bool(getattr(self.feed, "stream_healthy", lambda: False)())
        try:
            import livestate
            summary = {"at": now_naive().isoformat(timespec="seconds"), "tf": tf,
                       "setups": len(results), "symbols": len(watchlist),
                       "secs": getattr(self, "last_scan_secs", 0.0),
                       "rest_calls": getattr(self, "last_scan_rest", 0), "stream": healthy}
            livestate.scan_summary(summary)
            livestate.heartbeat({"last_scan": summary["at"], "scan_secs": summary["secs"]})
        except Exception as exc:
            logger.debug("[Redis] scan summary skipped: %s", exc)
        tm = self.last_scan_timing or {}
        logger.info("[Scanner] %s scan complete - %d setup(s) from %d symbol(s) in %.1fs "
                    "(checks %.1fs, db write %.1fs, candle REST calls %d, stream %s)",
                    tf, len(results), len(watchlist), getattr(self, "last_scan_secs", 0.0),
                    tm.get("compute", 0.0), tm.get("db", 0.0),
                    getattr(self, "last_scan_rest", 0), "up" if healthy else "down")
        return results

    async def run_cycle(self, timeframe: str = None, force: bool = False) -> List[Dict]:
        """Scan, then persist whatever passes. This is what the scheduler calls."""
        setups = await self.scan_all(timeframe, force=force)
        if not self.engine:
            return setups

        # Portfolio risk: loss limits stop new signals; sector cap trims them.
        if setups:
            import risk
            stop = risk.loss_limit_reason()
            if stop:
                logger.info("[Risk] %s - %d setup(s) not recorded", stop, len(setups))
                for st in setups:
                    self._log_scan(st["symbol"], st["timeframe"], st.get("meta", {}),
                                   passed=False, reason=stop, composite=st.get("composite_score"))
                setups = []
            else:
                setups = risk.apply_sector_cap(setups)

        # Sector trend (soft): tag each stock setup; aligned ones rank first.
        if setups:
            import sector_trend
            for st in setups:
                try:
                    await sector_trend.tag(self.feed, st)
                except Exception as exc:
                    logger.debug("[Sector] %s tag failed: %s", st.get("symbol"), exc)
                st["rank_score"] = sector_trend.rank_key(st)
                m = st.get("meta") or {}
                if m.get("adx_low") or m.get("sector_note"):
                    logger.info("[Scanner] %s %s rank %.2f | %s%s", st["symbol"], st["direction"],
                                st["rank_score"], m.get("sector_note") or "",
                                " | LOW-ADX" if m.get("adx_low") else "")

        # F&O ban safety net (list may have been refreshed mid-scan).
        if setups:
            import banlist
            keep = []
            for st in setups:
                if banlist.is_banned(st["symbol"]):
                    self._log_scan(st["symbol"], st["timeframe"], st.get("meta", {}), passed=False,
                                   reason="In F&O ban period - no new positions",
                                   composite=st.get("composite_score"))
                else:
                    keep.append(st)
            setups = keep

        # Kill switch (Redis): no new signals while it is on.
        if setups:
            import livestate
            if livestate.kill_switch_on():
                logger.warning("[Scanner] Kill switch ON - %d setup(s) not recorded", len(setups))
                for st in setups:
                    self._log_scan(st["symbol"], st["timeframe"], st.get("meta", {}), passed=False,
                                   reason="Kill switch on", composite=st.get("composite_score"))
                setups = []

        # Strict cap: trim to what the budget allows, best ranked first.
        if self.budget:
            setups = self.budget.take(setups)

        # Positions open across days, capped as a whole.
        if cfg.MAX_OPEN_POSITIONS > 0 and setups:
            with session_scope() as db:
                open_now = (db.query(Signal)
                              .filter(Signal.status.in_(["OPEN", "RUNNING"]),
                                      not_one_hour()).count())
            room = max(0, cfg.MAX_OPEN_POSITIONS - open_now)
            if len(setups) > room:
                ranked = sorted(setups, key=lambda x: -x.get("rank_score", x.get("composite_score", 0.0)))
                logger.info("[Scanner] %d open position(s), cap %d - keeping %d of %d setup(s)",
                            open_now, cfg.MAX_OPEN_POSITIONS, room, len(setups))
                setups = ranked[:room]

        created = []
        for setup in setups:
            try:
                signal = await self.engine.create_signal(setup)
                if signal:
                    created.append(signal)
            except Exception as exc:
                logger.exception("[Scanner] Could not record signal for %s: %s", setup["symbol"], exc)

        if self.budget:
            self.budget.notify_if_exhausted()
        if watch.enabled():
            try:
                watch.update_outcomes()
            except Exception as exc:
                logger.warning("[Watch] Outcome update failed: %s", exc)
        return created

    async def _tag_ready_sectors(self, ready: List[Dict]) -> None:
        """Sector trend for each ready stock, for the side it would break; with
        the One Hour sector gate on, an 'against' sector means it would be
        rejected, so it is not counted as ready to trade."""
        try:
            import sector_trend
        except Exception:
            return
        for r in ready:
            if r.get("index"):
                continue
            probe = {"symbol": r["symbol"], "direction": r["side"], "meta": {}}
            try:
                await sector_trend.tag(self.feed, probe)
            except Exception:
                continue
            m = probe["meta"]
            r["sector"] = m.get("sector_trend")
            r["sector_index"] = m.get("sector_index")
            if cfg.ONEHOUR_SECTOR_GATE and m.get("sector_trend") == -1:
                r["score_ok"] = False
                r["blocked"] = "sector against"

    def _publish_ready(self, ready: List[Dict], scanned: int, premarket: bool = False) -> None:
        """Ready-to-break-out list -> Redis for the dashboard (17 Dec 2026)."""
        # Closest to the break level first, score second (26 Dec 2026: distance
        # predicts the break and its side; the pre-score adds little).
        ready = sorted(ready, key=lambda r: (r.get("dist_pct") if r.get("dist_pct") is not None else 99,
                                             -(r.get("score") or 0)))
        payload = {"at": now_naive().isoformat(timespec="seconds"), "scanned": scanned,
                   "count": len(ready), "score_ok": sum(1 for r in ready if r.get("score_ok")),
                   "min_score": cfg.EQ_MIN_COMPOSITE, "premarket": premarket, "rows": ready}
        self.last_ready = payload
        try:
            import livestate
            livestate.ready_list(payload)
        except Exception as exc:
            logger.debug("[Ready] publish skipped: %s", exc)

    # ------------------------------------------------------------------ #
    async def run_onehour_cycle(self, ready_only: bool = False) -> List[Dict]:
        """
        One Hour paper track (7 Nov 2026), run right after the 15m cycle so it
        can never delay a 15m signal. Same filters, entry checks, option plan
        and position manager; squeeze on completed 1-hour bars; no time-based
        rules. Own caps (ONEHOUR_MAX_PER_DAY / ONEHOUR_MAX_OPEN); signals are
        saved as timeframe "1h" and kept out of every 15m count and alert.
        """
        # ready_only (18 Dec 2026): the pre-market run - builds the "Ready to break
        # out" list from the previous session's candles, never creates a signal.
        if not cfg.ONEHOUR_ENABLED or not self.engine:
            return []
        if ready_only:
            if not cfg.READY_LIST:
                return []
        elif not MarketClock.is_market_open():
            return []
        import livestate
        if livestate.kill_switch_on() and not ready_only:
            return []
        max_day = cfg.ONEHOUR_MAX_PER_DAY or cfg.MAX_SIGNALS_PER_DAY
        max_open = cfg.ONEHOUR_MAX_OPEN or cfg.MAX_OPEN_POSITIONS
        with session_scope() as db:
            today = (db.query(Signal).filter(Signal.timeframe == ONE_HOUR_TF,
                                             Signal.timestamp >= today_start()).count())
            open_now = (db.query(Signal).filter(Signal.timeframe == ONE_HOUR_TF,
                                                Signal.status.in_(["OPEN", "RUNNING"])).count())
        room = min(max_day - today if max_day > 0 else 10 ** 6,
                   max_open - open_now if max_open > 0 else 10 ** 6)
        if room <= 0 and not cfg.READY_LIST:
            return []
        room = 0 if ready_only else max(0, room)
        try:
            import banlist
            watchlist = [s for s in self.symbols() if not banlist.is_banned(s)]
        except Exception:
            watchlist = self.symbols()

        import time as _t
        t0 = _t.monotonic()
        self._log_buf = []
        self._ready_buf = []
        try:
            outcomes = await asyncio.gather(
                *[self._scan_symbol(sym, cfg.TIMEFRAME, one_hour=True) for sym in watchlist],
                return_exceptions=True)
        finally:
            buf, self._log_buf = self._log_buf, None
            ready, self._ready_buf = self._ready_buf, None
            if buf:
                await asyncio.to_thread(self._write_scan_logs, buf)
        if cfg.READY_LIST:
            await self._tag_ready_sectors(ready or [])
            self._publish_ready(ready or [], len(watchlist), premarket=ready_only)
        if ready_only:
            logger.info("[1H] Pre-market ready list - %d stock(s) in a 1-hour squeeze, %d checked in %.1fs",
                        len(ready or []), len(watchlist), _t.monotonic() - t0)
            return []
        if not cfg.SCAN_15M_ENABLED:
            # One Hour only: this cycle is the scan the dashboard reports.
            self.last_scan_at = now_naive()
            self.last_scan_secs = round(_t.monotonic() - t0, 1)
            try:
                import livestate
                summary = {"at": now_naive().isoformat(timespec="seconds"), "tf": ONE_HOUR_TF,
                           "setups": 0, "symbols": len(watchlist), "secs": self.last_scan_secs,
                           "rest_calls": 0,
                           "stream": bool(getattr(self.feed, "stream_healthy", lambda: False)())}
                livestate.scan_summary(summary)
                livestate.heartbeat({"last_scan": summary["at"], "scan_secs": summary["secs"]})
            except Exception as exc:
                logger.debug("[Redis] scan summary skipped: %s", exc)
        setups = []
        for sym, out in zip(watchlist, outcomes):
            if isinstance(out, Exception):
                logger.debug("[1H] %s failed: %s", sym, out)
            elif out:
                setups.append(out)
        logger.info("[1H] One Hour scan - %d setup(s), %d checked in %.1fs (room %d, ready %d)",
                    len(setups), len(buf or []), _t.monotonic() - t0, room, len(ready or []))
        if not setups or room <= 0:
            return []

        import sector_trend
        for st in setups:
            try:
                await sector_trend.tag(self.feed, st)
            except Exception as exc:
                logger.debug("[Sector] %s tag failed: %s", st.get("symbol"), exc)
            st["rank_score"] = sector_trend.rank_key(st)
        if cfg.ONEHOUR_SECTOR_GATE:
            keep = []
            for st in setups:
                m = st.get("meta") or {}
                if m.get("sector_trend") == -1:
                    why = f"Sector against entry ({m.get('sector_note') or m.get('sector_index')})"
                    logger.info("[1H] %s %s rejected: %s", st["symbol"], st.get("direction"), why)
                    self._log_scan(st["symbol"], ONE_HOUR_TF, m, passed=False, reason=why,
                                   composite=st.get("composite_score"))
                else:
                    keep.append(st)
            setups = keep
        setups = sorted(setups, key=lambda x: -x.get("rank_score", x.get("composite_score", 0.0)))[:room]
        created = []
        for setup in setups:
            setup["triggered_by"] = "one_hour"
            try:
                sig = await self.engine.create_signal(setup)
                if sig:
                    created.append(sig)
            except Exception as exc:
                logger.exception("[1H] Could not record signal for %s: %s", setup["symbol"], exc)
        return created

    # ------------------------------------------------------------------ #
    async def _scan_symbol(self, symbol: str, timeframe: str, one_hour: bool = False) -> Optional[Dict]:
        # one_hour: the One Hour paper track - squeeze on completed 1-hour
        # bars, same filters and 5-minute entries, saved as timeframe "1h".
        label = ONE_HOUR_TF if one_hour else timeframe
        # ---- stage 1: candles only. Cheap, and it decides everything else. ----
        hybrid = self._hybrid(timeframe) or one_hour
        bars = max(cfg.HISTORY_BARS, cfg.SQUEEZE_HISTORY_BARS) if hybrid else cfg.HISTORY_BARS
        if one_hour:
            bars = max(bars, ONEHOUR_HISTORY_BARS)
        if self.store and cfg.USE_CANDLE_STORE:
            df = await self.store.get(symbol, timeframe, bars, use_futures=cfg.signal_use_futures)
        else:
            df = await self.feed.get_historical(symbol, timeframe, bars,
                                                use_futures=cfg.signal_use_futures)

        # Only closed candles are scored. The last row from Kite (and from the
        # websocket builder) is the bar still forming; judged 20 seconds in,
        # its close is a print and its volume is a sliver.
        df = session_only(df)
        if cfg.SCAN_CLOSED_BARS_ONLY:
            df, why = self._closed_bars_only(df)
            if why:
                if not one_hour:
                    self._log_scan(symbol, timeframe, {}, passed=False, reason=why)
                return None
        full_df = df
        if one_hour:
            # 1-hour bars need ~2 weeks of 5-minute history; the checks
            # themselves see the same 5-minute window as the 15m track.
            sqz_df = self._completed_bars(full_df, cfg.ONEHOUR_SQUEEZE_TF)
            with one_hour_rules():
                if not self._worth_a_second_look(sqz_df, True):
                    return None
            df = full_df.tail(max(cfg.HISTORY_BARS, cfg.SQUEEZE_HISTORY_BARS)).reset_index(drop=True)

        htf = None
        if cfg.HTF_ALIGNMENT:
            htf = await self._higher_timeframe(symbol, df)

        # Hybrid mode: the squeeze is judged on COMPLETED 15-minute bars built
        # from the 5-minute frame. The 15-minute bar still forming is dropped -
        # its bands would move under us between the three 5-minute scans.
        if not one_hour:
            sqz_df = self._completed_squeeze_bars(df) if hybrid else None

        latest = df.iloc[-1]

        # ---- stage 2: only pay for open interest if the setup is still alive ----
        # Roughly 2% of bars produce a squeeze release, so this skips the OI call
        # for ~98% of symbol-scans. At 200 symbols that is the difference between
        # a workable budget and a rate-limit wall.
        oi = None
        if one_hour:
            with one_hour_rules():
                alive = self._worth_a_second_look(sqz_df, True)
        else:
            alive = self._worth_a_second_look(sqz_df if hybrid else df, hybrid)
        if cfg.USE_OI_FILTER and alive:
            # Kite returns open interest inside the candles, so the change is a
            # real bar-over-bar figure rather than the difference between two
            # polled snapshots taken at arbitrary moments. Fall back to polling
            # only when the feed cannot supply it.
            oi = self._oi_from_candles(df)
            if oi is None:
                oi = await self._oi_change(symbol, float(latest["close"]))

        vol_baseline = None
        if cfg.OPEN_VOLUME_BASELINE and alive:
            vol_baseline = self._opening_volume_baseline(symbol, timeframe, latest["timestamp"])

        if one_hour:
            # One Hour rules (see one_hour_rules). Synchronous, so the
            # overrides cannot leak into another coroutine.
            with one_hour_rules(), filter_toggles.applied(True):
                result = self.filters.apply_all(df, htf=htf, oi=oi, symbol=symbol,
                                                sqz_df=sqz_df, vol_baseline=vol_baseline)
        else:
            with filter_toggles.applied(False):
                result = self.filters.apply_all(df, htf=htf, oi=oi, symbol=symbol,
                                                sqz_df=sqz_df, vol_baseline=vol_baseline)

        self._log_scan(symbol, label, result.meta,
                       passed=result.passed,
                       reason=result.reason,
                       composite=result.scores.get("composite"),
                       factors=result.scores)

        # Dashboard "Ready to break out" (17 Dec 2026): qualifying 1-hour coil,
        # price still inside its range.
        if one_hour and cfg.READY_LIST and result.meta.get("coil_state") == "inside":
            buf = getattr(self, "_ready_buf", None)
            if buf is not None:
                try:
                    with one_hour_rules(), filter_toggles.applied(True):
                        r = self.filters.readiness(df, htf=htf, oi=oi, symbol=symbol,
                                                   hi=result.meta.get("squeeze_high"),
                                                   lo=result.meta.get("squeeze_low"))
                    if r:
                        r.update({"symbol": symbol, "squeeze_bars": result.meta.get("squeeze_bars"),
                                  "squeeze_start": result.meta.get("squeeze_start"),
                                  "in_squeeze": result.meta.get("in_squeeze"),
                                  "index": cfg.is_index(symbol)})
                        buf.append(r)
                except Exception as exc:
                    logger.debug("[Ready] %s skipped: %s", symbol, exc)

        # Remember coils that are armed but not yet broken, for the tick-level
        # early alert (rule 6, secondary trigger).
        m = result.meta
        if not one_hour:
            if m.get("coil_state") == "inside" and m.get("squeeze_high") and m.get("squeeze_low"):
                self._armed[symbol] = (float(m["squeeze_high"]), float(m["squeeze_low"]))
            else:
                self._armed.pop(symbol, None)

        if not result.passed:
            logger.debug("[Scanner] %s rejected: %s", symbol, result.reason)
            if watch.enabled() and not one_hour:
                self._watch(symbol, df, htf, oi, sqz_df, vol_baseline, timeframe, result.reason)
            return None

        # Market-regime gates (29 Nov 2026): INDIA VIX percentile and N-day
        # trend. Only reached by setups that passed every other check, so the
        # daily-candle fetch costs a handful of calls a day.
        try:
            regime_why = await self.regime.check(symbol, result.direction, one_hour)
        except Exception as exc:
            logger.warning("[Regime] %s check failed (%s) - passing", symbol, exc)
            regime_why = None
        if regime_why:
            logger.info("[Scanner] %s %s rejected: %s", symbol, result.direction, regime_why)
            self._log_scan(symbol, label, result.meta, passed=False, reason=regime_why,
                           composite=result.scores.get("composite"), factors=result.scores)
            return None

        blocked = (self._one_hour_block(symbol) if one_hour
                   else self._cooldown_reason(symbol, result.direction))
        if blocked:
            logger.info("[Scanner] %s %s suppressed: %s", symbol, result.direction, blocked)
            return None

        atr_val = float(atr(df, cfg.ATR_LENGTH).iloc[-1])
        if atr_val <= 0:
            return None

        # Higher-timeframe ATR: one of the floors under the stop. The 5-minute
        # ATR is at its cycle low right after a squeeze; the 15-minute one is
        # not compressed to the same degree.
        atr_htf = None
        if htf is not None and len(htf) >= cfg.ATR_LENGTH + 2:
            try:
                atr_htf = round(float(atr(htf, cfg.ATR_LENGTH).iloc[-1]), 2)
            except Exception:
                atr_htf = None

        # Positional: hourly ATR for an overnight-sized stop.
        atr_pos = None
        if cfg.is_positional and self.store:
            try:
                hourly = self.store.resample(df, cfg.POS_SL_ATR_TIMEFRAME)
                if len(hourly) >= cfg.ATR_LENGTH + 2:
                    atr_pos = round(float(atr(hourly, cfg.ATR_LENGTH).iloc[-1]), 2)
            except Exception as exc:
                logger.debug("[Scanner] %s hourly ATR unavailable: %s", symbol, exc)

        # Entry is the live price, because the bar we just scored is closed.
        bar_close = float(latest["close"])
        entry = bar_close
        if cfg.SCAN_CLOSED_BARS_ONLY and MarketClock.is_market_open():
            entry = await self._live_entry(symbol, bar_close)
            slip = abs(entry - bar_close)
            if slip > cfg.MAX_ENTRY_SLIP_ATR * atr_val:
                reason = (f"Already ran {slip:.2f} ({slip / atr_val:.1f} ATR) past the "
                          f"closed bar - not chasing")
                self._log_scan(symbol, label, result.meta, passed=False, reason=reason,
                               composite=result.scores.get("composite"), factors=result.scores)
                return None
            hi, lo = result.meta.get("squeeze_high"), result.meta.get("squeeze_low")
            back_inside = ((result.direction == "LONG" and hi is not None and entry <= hi) or
                           (result.direction == "SHORT" and lo is not None and entry >= lo))
            if back_inside:
                reason = f"Live price {entry:.2f} is back inside the squeeze range"
                self._log_scan(symbol, label, result.meta, passed=False, reason=reason,
                               composite=result.scores.get("composite"), factors=result.scores)
                return None

        lot_size = 0
        try:
            lot_size = int(self.feed.lot_size(symbol) or 0)
        except Exception as exc:
            logger.debug("[Scanner] %s lot size unavailable from feed: %s", symbol, exc)

        return {
            "symbol": symbol,
            "timeframe": label,
            "direction": result.direction,
            "entry": round(entry, 2),
            "bar_close": round(bar_close, 2),
            "atr": round(atr_val, 2),
            "atr_htf": atr_htf,
            "atr_pos": atr_pos,
            "squeeze_high": result.meta.get("squeeze_high"),
            "squeeze_low": result.meta.get("squeeze_low"),
            "bar_high": result.meta.get("bar_high"),
            "bar_low": result.meta.get("bar_low"),
            "lot_size": lot_size,
            "scores": result.scores,
            "meta": result.meta,
            "composite_score": result.scores.get("composite", 0.0),
            "bar_time": latest["timestamp"],
            "timestamp": now_naive(),
        }

    # ------------------------------------------------------------------ #
    def _watch(self, symbol, df, htf, oi, sqz_df, vol_baseline, timeframe, live_reason) -> None:
        """
        Watch-only setup (cfg.WATCH_DETECTOR): same checks, different coil.
        Synchronous on purpose - the detector swap must not span an await.
        Never raises into the live scan.
        """
        try:
            hybrid = sqz_df is not None
            with watch.watched_rules():
                if not self._worth_a_second_look(sqz_df if hybrid else df, hybrid):
                    return
                oi_w = oi if oi is not None else (
                    self._oi_from_candles(df) if cfg.USE_OI_FILTER else None)
                vb = vol_baseline
                if vb is None and cfg.OPEN_VOLUME_BASELINE:
                    vb = self._opening_volume_baseline(symbol, timeframe, df.iloc[-1]["timestamp"])
                res = self.filters.apply_all(df, htf=htf, oi=oi_w, symbol=symbol,
                                             sqz_df=sqz_df, vol_baseline=vb)
            if not res.passed or watch.already_watching(symbol, res.direction):
                return
            atr_val = float(atr(df, cfg.ATR_LENGTH).iloc[-1])
            if atr_val <= 0 or not self.engine:
                return
            atr_htf = atr_pos = None
            if htf is not None and len(htf) >= cfg.ATR_LENGTH + 2:
                atr_htf = float(atr(htf, cfg.ATR_LENGTH).iloc[-1])
            if cfg.is_positional and self.store:
                hourly = self.store.resample(df, cfg.POS_SL_ATR_TIMEFRAME)
                if len(hourly) >= cfg.ATR_LENGTH + 2:
                    atr_pos = float(atr(hourly, cfg.ATR_LENGTH).iloc[-1])
            lot = 0
            try:
                lot = int(self.feed.lot_size(symbol) or 0)
            except Exception:
                lot = 0
            setup = {"symbol": symbol, "direction": res.direction,
                     "entry": float(df.iloc[-1]["close"]), "atr": atr_val,
                     "atr_htf": atr_htf, "atr_pos": atr_pos, "lot_size": lot,
                     "squeeze_high": res.meta.get("squeeze_high"),
                     "squeeze_low": res.meta.get("squeeze_low"),
                     "bar_high": res.meta.get("bar_high"), "bar_low": res.meta.get("bar_low")}
            levels = self.engine.calculate_levels(setup)
            if levels:
                watch.record(symbol, res, levels, df.iloc[-1]["timestamp"], live_reason)
        except Exception as exc:
            logger.warning("[Watch] %s skipped: %s", symbol, exc)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _closed_bars_only(df: pd.DataFrame):
        """
        Drop the forming bar. Returns (frame, reason) - a non-empty reason
        means there is nothing scannable this cycle and says why, so the scan
        log can tell "no closed bar yet" apart from "broker is late".

        Outside market hours every stored bar is closed, so a forced scan on
        a weekend still has a frame to work with.
        """
        if df is None or df.empty:
            return df, "No candles"
        if not MarketClock.is_market_open():
            return df, None

        bar_start = _floor_to_bar(now_naive(), cfg.BAR_MINUTES)
        stamps = pd.to_datetime(df["timestamp"])
        closed = df[stamps < bar_start]
        if closed.empty:
            return closed, "No closed candle yet this session"

        last = pd.Timestamp(closed["timestamp"].iloc[-1])
        expected = bar_start - timedelta(minutes=cfg.BAR_MINUTES)
        session_open = bar_start.replace(hour=9, minute=15, second=0, microsecond=0)
        if expected < session_open:
            # 09:15-09:19: the session's first bar is still forming, so the
            # newest closed bar is yesterday's. Nothing new to judge yet.
            return closed, "First bar of the session still forming"
        if last < expected:
            return closed, (f"Last closed bar is {last:%H:%M}, expected {expected:%H:%M} - "
                            f"broker has not published it yet")
        return closed.reset_index(drop=True), None

    async def _live_entry(self, symbol: str, fallback: float) -> float:
        """Live price (SIGNAL_SOURCE series) for the entry; the closed bar's close if the quote fails."""
        sq = getattr(self.feed, "stream_quote", None)
        sq = sq(symbol, max_age=5.0) if sq else None
        if sq and sq.get("ltp"):
            return float(sq["ltp"])            # streamed tick, no REST round trip
        try:
            quote = await self.feed.get_live_quote(symbol, use_futures=cfg.signal_use_futures)
            ltp = float(quote.get("ltp") or 0)
            if ltp > 0 and not quote.get("stale"):
                return ltp
            logger.warning("[Scanner] %s live quote unusable (ltp=%s, stale=%s) - "
                           "entering at the bar close", symbol, ltp, quote.get("stale"))
        except Exception as exc:
            logger.warning("[Scanner] %s live quote failed (%s) - entering at the bar close",
                           symbol, exc)
        return fallback

    # ------------------------------------------------------------------ #
    async def _higher_timeframe(self, symbol: str, ltf: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        Derive the HTF from bars already in hand rather than making a second
        request. Besides saving a call per symbol per cycle, it removes a real
        bug class: independently fetched 5m and 15m series can disagree at the
        boundary, so the trend filter ends up judging a slightly different
        market than the trigger.
        """
        if self.store and cfg.DERIVE_HTF:
            try:
                htf = self.store.resample(ltf, cfg.HTF_TIMEFRAME)
                if len(htf) >= cfg.HTF_EMA_LEN + 2:
                    return htf
                logger.debug("[Scanner] %s: derived HTF too short (%d bars), fetching",
                             symbol, len(htf))
            except Exception as exc:
                logger.warning("[Scanner] %s HTF resample failed: %s", symbol, exc)
        try:
            if self.store and cfg.USE_CANDLE_STORE:
                return await self.store.get(symbol, cfg.HTF_TIMEFRAME, cfg.HTF_BARS)
            return await self.feed.get_historical(symbol, cfg.HTF_TIMEFRAME, cfg.HTF_BARS)
        except Exception as exc:
            logger.warning("[Scanner] %s higher timeframe unavailable: %s", symbol, exc)
            return None

    @staticmethod
    def _hybrid(timeframe: str) -> bool:
        """15-minute squeeze with 5-minute entries."""
        return cfg.SQUEEZE_TIMEFRAME == "15m" and timeframe == "5m"

    def _completed_squeeze_bars(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        15-minute bars resampled from closed 5-minute bars, keeping only
        buckets that are complete. Only the last bucket can be partial: it is
        complete once the 5-minute bar starting 10 minutes into it exists.
        """
        if df is None or df.empty or not self.store:
            return None
        sq = self.store.resample(df, cfg.SQUEEZE_TIMEFRAME)
        if sq.empty:
            return sq
        last_5m = pd.Timestamp(df["timestamp"].iloc[-1])
        last_bucket = pd.Timestamp(sq["timestamp"].iloc[-1])
        if last_bucket + timedelta(minutes=15) > last_5m + timedelta(minutes=5):
            sq = sq.iloc[:-1]
        return sq.reset_index(drop=True)

    def _completed_bars(self, df: pd.DataFrame, tf: str) -> Optional[pd.DataFrame]:
        """Bars of any timeframe (e.g. 60m) from closed 5-minute bars, complete ones only."""
        if df is None or df.empty or not self.store:
            return None
        from indicators import bar_done_times
        sq = self.store.resample(df, tf)
        if sq.empty:
            return sq
        last_close = pd.Timestamp(df["timestamp"].iloc[-1]) + timedelta(minutes=5)
        done = bar_done_times(sq)
        return sq[done <= np.datetime64(last_close)].reset_index(drop=True)

    @staticmethod
    def _one_hour_block(symbol: str) -> Optional[str]:
        """One Hour track: one open trade per symbol; no cooldown (data-based)."""
        with session_scope() as db:
            n = (db.query(Signal)
                   .filter(Signal.symbol == symbol, Signal.timeframe == ONE_HOUR_TF,
                           Signal.status.in_(["OPEN", "RUNNING"])).count())
        return f"{n} One Hour position already open" if n else None

    def _opening_volume_baseline(self, symbol: str, timeframe: str, bar_ts) -> Optional[float]:
        """
        Average volume of this same 5-minute slot over the previous
        OPEN_BASELINE_DAYS sessions, read from stored candles (no Kite call).
        None outside the opening window or with too little history, in which
        case the normal rolling average is used.
        """
        if not self.store:
            return None
        ts = pd.Timestamp(bar_ts)
        hh, mm = (int(x) for x in cfg.OPEN_BASELINE_UNTIL.split(":")[:2])
        if (ts.hour, ts.minute) >= (hh, mm):
            return None
        key = (symbol, timeframe, ts.date(), ts.hour, ts.minute)
        if key in self._baseline_cache:
            return self._baseline_cache[key]
        if len(self._baseline_cache) > 5000:
            self._baseline_cache.clear()
        val = self._opening_volume_baseline_read(symbol, timeframe, ts)
        self._baseline_cache[key] = val
        return val

    def _opening_volume_baseline_read(self, symbol: str, timeframe: str, ts) -> Optional[float]:
        try:
            hist = self.store.read(symbol, timeframe, 75 * (cfg.OPEN_BASELINE_DAYS + 2))
        except Exception as exc:
            logger.debug("[Scanner] %s opening baseline unavailable: %s", symbol, exc)
            return None
        if hist is None or hist.empty:
            return None
        stamps = pd.to_datetime(hist["timestamp"])
        same_slot = hist[(stamps.dt.hour == ts.hour) & (stamps.dt.minute == ts.minute)
                         & (stamps.dt.normalize() < ts.normalize())]
        vols = pd.to_numeric(same_slot["volume"], errors="coerce").dropna()
        vols = vols[vols > 0].tail(cfg.OPEN_BASELINE_DAYS)
        if len(vols) < cfg.OPEN_BASELINE_MIN_DAYS:
            return None
        return float(vols.mean())

    def on_early(self, alerts: List[Dict]) -> None:
        """
        Live price crossed a remembered coil range (tick level). An alert only:
        the trade still needs the 5-minute close and every check.
        """
        if not hasattr(self, "_early_sent"):
            self._early_sent = set()
        for a in alerts:
            day = a["at"].date() if hasattr(a.get("at"), "date") else now_naive().date()
            key = (a["symbol"], a["side"], round(a["hi"], 2), round(a["lo"], 2), day)
            if key in self._early_sent:
                continue
            self._early_sent.add(key)
            import livestate
            if livestate.early_seen(f"{a['symbol']}|{a['side']}|{key[2]}|{key[3]}"):
                continue                       # already sent before a restart
            side = "CALL" if a["side"] > 0 else "PUT"
            level = a["hi"] if a["side"] > 0 else a["lo"]
            msg = (f"EARLY {side} {a['symbol']}: live {a['price']:.2f} crossed the squeeze "
                   f"{'high' if a['side'] > 0 else 'low'} {level:.2f} - waiting for the 5-min close "
                   f"and checks")
            logger.info("[Early] %s", msg)
            livestate.publish("early", {"symbol": a["symbol"], "side": side, "price": a["price"],
                                        "level": level})
            self._log_scan(a["symbol"], cfg.TIMEFRAME,
                           {"squeeze_high": a["hi"], "squeeze_low": a["lo"], "close": a["price"],
                            "coil_state": "early"},
                           passed=False, reason=msg)
            if self.notifier and cfg.EARLY_ALERT_TELEGRAM:
                try:
                    asyncio.ensure_future(self.notifier.send("⚡ " + msg))
                except Exception as exc:
                    logger.debug("[Early] alert send failed: %s", exc)

    @staticmethod
    def _worth_a_second_look(df: pd.DataFrame, hybrid: bool = False) -> bool:
        """Stage-1 triage: has a squeeze released recently enough to matter?"""
        if df is None or df.empty:
            return False
        try:
            for _name, in_sqz, dur, fired in compression_setups(df, cfg):
                if hybrid and bool(in_sqz.iloc[-1]) and int(dur.iloc[-1]) >= cfg.MIN_SQUEEZE_BARS:
                    return True
                if bars_since(fired) <= cfg.MAX_BARS_SINCE_FIRE:
                    return True
                if hybrid and cfg.BREAKOUT_MODE == "first_break":
                    # Coil memory: a qualifying coil that ended recently can
                    # still be broken out of after the bands have widened.
                    sq = in_sqz.to_numpy(dtype=bool)
                    idx = np.flatnonzero(sq[-(cfg.COIL_MEMORY_BARS + 1):])
                    if idx.size:
                        last = len(sq) - (cfg.COIL_MEMORY_BARS + 1) + int(idx[-1])
                        if int(dur.iloc[last]) >= cfg.MIN_SQUEEZE_BARS:
                            return True
                    # a qualifying coil anywhere inside the memory window
                    window = dur.iloc[-(cfg.COIL_MEMORY_BARS + 1):]
                    if (window >= cfg.MIN_SQUEEZE_BARS).any():
                        return True
            return False
        except Exception:
            return True   # when in doubt, do the full check

    @staticmethod
    def _oi_from_candles(df: pd.DataFrame) -> Optional[Dict]:
        """Bar-over-bar OI change, when the feed embeds OI in the candles."""
        if "oi" not in df.columns or len(df) < 2:
            return None
        series = pd.to_numeric(df["oi"], errors="coerce").dropna()
        if len(series) < 2:
            return None
        current, previous = float(series.iloc[-1]), float(series.iloc[-2])
        if previous <= 0 or current <= 0:
            return None
        return {"oi": current, "prev_oi": previous,
                "change_pct": (current - previous) / previous * 100,
                "source": "candle"}

    async def _oi_change(self, symbol: str, price: float) -> Optional[Dict]:
        """
        Compare current OI against the previous stored reading. Returns None when
        OI is unavailable so the filter can score it as unknown instead of
        assuming a buildup.
        """
        if not cfg.USE_OI_FILTER:
            return None
        try:
            oi_now = await self.feed.get_oi(symbol)
        except Exception as exc:
            logger.warning("[Scanner] OI fetch failed for %s: %s", symbol, exc)
            return None
        if not oi_now:
            return None

        with session_scope() as db:
            prev = (db.query(OISnapshot)
                      .filter(OISnapshot.symbol == symbol)
                      .order_by(OISnapshot.timestamp.desc())
                      .first())
            db.add(OISnapshot(symbol=symbol, oi=float(oi_now), price=price, timestamp=now_naive()))
            if not prev or not prev.oi:
                return None
            change_pct = ((float(oi_now) - float(prev.oi)) / float(prev.oi)) * 100

        return {"oi": float(oi_now), "prev_oi": float(prev.oi), "change_pct": change_pct}

    def _cooldown_reason(self, symbol: str, direction: str) -> Optional[str]:
        cutoff = now_naive() - timedelta(minutes=cfg.COOLDOWN_BARS * cfg.BAR_MINUTES)
        with session_scope() as db:
            open_count = (db.query(Signal)
                            .filter(Signal.symbol == symbol,
                                    Signal.status.in_(["OPEN", "RUNNING"]),
                                    not_one_hour())
                            .count())
            if open_count >= cfg.MAX_OPEN_PER_SYMBOL:
                return f"{open_count} position already open"

            recent = (db.query(Signal)
                        .filter(Signal.symbol == symbol,
                                Signal.direction == direction,
                                Signal.timestamp >= cutoff,
                                not_one_hour())
                        .count())
            if recent:
                return f"cooldown active ({cfg.COOLDOWN_BARS} bars)"

        # The daily cap is owned by SignalBudget - see run_cycle().
        return None

    def _log_scan(self, symbol: str, timeframe: str, meta: Dict, passed: bool,
                  reason: str, composite: float = None,
                  factors: Optional[Dict] = None) -> None:
        row = dict(
            symbol=symbol, timeframe=timeframe,
            in_squeeze=bool(meta.get("in_squeeze", False)),
            squeeze_bars=int(meta.get("squeeze_bars", 0)),
            bars_since_fire=int(meta.get("bars_since_fire", 0)),
            fired=bool(meta.get("bars_since_fire", 9999) == 0),
            close=meta.get("close"),
            adx_value=meta.get("adx_value"),
            rsi_value=meta.get("rsi_value"),
            vol_ratio=meta.get("vol_ratio"),
            oi_change_pct=meta.get("oi_change_pct"),
            composite_score=composite,
            passed=passed,
            rejection_reason=None if passed else (reason or "")[:250],
            factors=factors or None,
            timestamp=now_naive(),
        )
        buf = getattr(self, "_log_buf", None)
        if buf is not None:
            buf.append(row)          # written in one batch at the end of the scan
            return
        self._write_scan_logs([row])

    @staticmethod
    def _write_scan_logs(rows: List[Dict]) -> None:
        if not rows:
            return
        try:
            from sqlalchemy import insert
            with session_scope() as db:
                db.execute(insert(ScanLog), rows)       # one executemany
        except Exception as exc:
            logger.error("[Scanner] Could not write %d scan log(s): %s", len(rows), exc)

    # ------------------------------------------------------------------ #
    async def get_index_snapshots(self) -> List[Dict]:
        """
        Live index cards for the dashboard.

        A quote the feed itself flags as `stale` (Kite failed and this is a
        replayed cache, see KiteFeed.get_live_quote) is still returned here so
        the caller can decide, but it is NOT written to index_snapshots. If it
        were, the row would carry `timestamp=now()` on a price that never
        actually moved - the card looks freshly updated while quietly showing
        an old number. Skipping the write leaves the last genuinely live row
        in place, so its timestamp visibly falls behind and the dashboard can
        flag it instead of hiding it.
        """
        async def one(symbol: str):
            quote = await self.feed.get_live_quote(symbol, use_futures=False)
            return {
                "symbol": symbol,
                "ltp": quote["ltp"],
                "open_price": quote["open"],
                "high": quote["high"],
                "low": quote["low"],
                "prev_close": quote["prev_close"],
                "change_pct": round(daily_change_pct(quote["ltp"], quote["prev_close"]), 2),
                "change_abs": round(quote["ltp"] - quote["prev_close"], 2),
                "volume": int(quote.get("volume") or 0),
                "oi": int(quote.get("oi") or 0),
                "stale": bool(quote.get("stale", False)),
            }

        outcomes = await asyncio.gather(*[one(s) for s in cfg.INDICES], return_exceptions=True)
        snapshots = [o for o in outcomes if not isinstance(o, Exception)]
        for symbol, o in zip(cfg.INDICES, outcomes):
            if isinstance(o, Exception):
                logger.warning("[Scanner] Snapshot failed for %s: %s", symbol, o)

        rows_to_write = []
        for snap in snapshots:
            if snap.get("stale"):
                logger.warning("[Scanner] %s quote is stale - not overwriting last snapshot", snap["symbol"])
                continue
            rows_to_write.append({k: v for k, v in snap.items() if k != "stale"})

        if rows_to_write:
            with session_scope() as db:
                for snap in rows_to_write:
                    db.add(IndexSnapshot(timestamp=now_naive(), **snap))
        return snapshots
