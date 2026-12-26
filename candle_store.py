"""
Candle store.

The point everything else follows from: **a closed candle never changes.** The
10:15 bar is the same object at 10:20, at 15:30, and next Tuesday. Re-downloading
200 bars every five minutes to learn about one new bar is the waste.

So candles live in the database, and each cycle asks the broker only for the
window it doesn't already have.

Two things this does NOT fix, and it's worth being clear about them:

* It reduces *payload*, not *call count*. The historical endpoint takes a date
  range, so the smallest possible request is still one day - one call per symbol
  per cycle either way. Fetching 75 bars instead of 200+ across 7 days is a big
  bandwidth saving and a small rate-limit saving.
* What actually cuts call count is `resample()` below: deriving 15-minute bars
  from stored 5-minute bars removes an entire API call per symbol per cycle, and
  guarantees the two timeframes agree with each other.
"""
import logging
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd
from sqlalchemy import and_

from clock import MarketClock, now_naive
from config import cfg
from database import Candle, session_scope
from feed_base import REQUIRED_COLUMNS
from feed_ws import splice

logger = logging.getLogger(__name__)

# Bars a full session produces, used to size backfill requests.
BARS_PER_SESSION = {"1m": 375, "3m": 125, "5m": 75, "10m": 38,
                    "15m": 25, "30m": 13, "60m": 7, "1d": 1}

TF_MINUTES = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "60m": 60}


def closed_only(df, timeframe: str):
    """Rows whose bar has fully closed by now (IST)."""
    if df is None or len(df) == 0 or timeframe not in TF_MINUTES:
        return df
    ts = pd.to_datetime(df["timestamp"])
    try:
        ts = ts.dt.tz_localize(None)
    except TypeError:
        pass
    end = ts + pd.Timedelta(minutes=TF_MINUTES[timeframe])
    return df[(end <= pd.Timestamp(now_naive())).to_numpy()]


SESSION_OPEN = (9, 15)
SESSION_CLOSE = (15, 30)


def session_only(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    Drop bars stamped outside 09:15-15:29 IST. The stream keeps ticking in the
    15:30-15:40 closing session, which left 15:30/15:35 "candles" in the store;
    they are not tradable prices and bent the next morning's indicators.
    """
    if df is None or df.empty or "timestamp" not in df:
        return df
    ts = pd.to_datetime(df["timestamp"])
    minutes = ts.dt.hour * 60 + ts.dt.minute
    keep = (minutes >= SESSION_OPEN[0] * 60 + SESSION_OPEN[1]) & \
           (minutes < SESSION_CLOSE[0] * 60 + SESSION_CLOSE[1])
    return df[keep].reset_index(drop=True) if not keep.all() else df


class CandleStore:
    def __init__(self, feed):
        self.feed = feed
        self.api_calls_saved = 0
        self.api_calls_made = 0
        # In-memory copy of stored history per (symbol, timeframe), so a scan
        # with a healthy stream needs no database read and no REST call; and
        # the last streamed bar already persisted, so only new bars are written.
        self._mem: Dict = {}
        self._persisted: Dict = {}
        self._short = set()
        self._deep_done = set()
        self._partial: Dict = {}          # (symbol, tf) -> stream bars seen only part-way
        # (symbol, tf) -> bar times replaced by the exchange's REST bar after the
        # open (26 Dec 2026, refresh_open_bar): the store's copy wins over the
        # stream's for these, exactly like a partial bar.
        self._rest_wins: Dict = {}
        # Scan speed (3 Nov 2026): while a scan runs, newly completed stream
        # bars are queued and written in ONE database session at the end
        # (was: one session with several round trips per stock per scan).
        self._defer = False
        self._pending: List = []

    # ------------------------------------------------------------------ #
    async def get(self, symbol: str, timeframe: str, bars: int,
                  use_futures: Optional[bool] = None) -> pd.DataFrame:
        """Session bars only (see session_only); otherwise as _get. The store holds
        ONE series per symbol - the SIGNAL_SOURCE one (spot or futures)."""
        if use_futures is None:
            use_futures = cfg.signal_use_futures
        return session_only(await self._get(symbol, timeframe, bars, use_futures))

    async def _get(self, symbol: str, timeframe: str, bars: int,
                   use_futures: Optional[bool] = None) -> pd.DataFrame:
        if use_futures is None:
            use_futures = cfg.signal_use_futures
        """
        Best available series: stored history, the REST gap if needed, and live
        streamed bars spliced on top.

        When the stream is healthy it supplies the current session, so the REST
        call is skipped entirely - that is where the token saving actually
        comes from. A stale stream falls back to REST rather than scanning
        frozen data.
        """
        live = self._live_bars(symbol, timeframe)
        stored = self._cached_read(symbol, timeframe, bars)
        last_ts = stored["timestamp"].iloc[-1] if len(stored) else None

        # Bars the stream joined mid-way (its first bar of the day, or after a
        # reconnect) are left out of `live`; the exchange's own bar from REST
        # is used instead. If the store does not hold that bar yet, fetch it.
        missing_partial = bool(self._partial.get((symbol, timeframe))) and not \
            self._partial[(symbol, timeframe)].issubset(set(pd.to_datetime(stored["timestamp"]))
                                                         if len(stored) else set())
        have_history = len(stored) >= bars * 0.9
        if live is not None and not live.empty and have_history and not missing_partial:
            self.api_calls_saved += 1
            return self._splice(symbol, timeframe, stored, live).tail(bars).reset_index(drop=True)

        if not missing_partial and not self._needs_refresh(last_ts, timeframe):
            self.api_calls_saved += 1
            logger.debug("[Store] %s %s served from cache (%d bars)", symbol, timeframe, len(stored))
            base = stored.tail(bars).reset_index(drop=True)
            return self._splice(symbol, timeframe, base, live) \
                if live is not None and not live.empty else base

        # Not enough depth stored (e.g. the One Hour track asks for ~2 weeks
        # after a series switch): fetch the full window once, not just the
        # bars since the last stored one. A symbol that is still short after
        # that (new listing) is remembered and not deep-fetched again.
        key = (symbol, timeframe)
        deep = (last_ts is None or not have_history) and key not in self._deep_done
        from_date = ((now_naive() - timedelta(days=self._days_for(timeframe, bars))).date()
                     if deep or last_ts is None else last_ts.date())
        fresh = await self.feed.get_historical(
            symbol, timeframe, bars, use_futures=use_futures, from_date=from_date)
        self.api_calls_made += 1

        # Kite returns the bar still forming as its last row. Never store it:
        # it would be kept as a final candle (8 Dec: the 09:16 REST fetch stored
        # a one-minute 09:15 bar, and the 09:20 scan used it because the
        # stream's own 09:15 bar was partial and so the store's copy won).
        self.write(symbol, timeframe, closed_only(fresh, timeframe))
        merged = self.read(symbol, timeframe, bars)
        self._mem[key] = merged
        if deep:
            self._deep_done.add(key)          # one deep fetch per symbol per run
        self._short.discard(key)
        base = merged if len(merged) else fresh
        return self._splice(symbol, timeframe, base, live).tail(bars).reset_index(drop=True) \
            if live is not None and not live.empty else base

    def _splice(self, symbol: str, timeframe: str, base: pd.DataFrame,
                live: pd.DataFrame) -> pd.DataFrame:
        """splice(), keeping the stored (REST) version of any bar the stream saw
        only part-way - splice() alone drops stored rows after the stream's first bar."""
        out = splice(base, live)
        partial = self._partial.get((symbol, timeframe))
        if not partial or base is None or base.empty:
            return out
        ts = pd.to_datetime(base["timestamp"])
        extra = base[ts.isin(partial) & ~ts.isin(pd.to_datetime(out["timestamp"]))]
        if extra.empty:
            return out
        return (pd.concat([out, extra], ignore_index=True)
                  .sort_values("timestamp").reset_index(drop=True))

    def _live_bars(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """
        Completed bars are persisted; the forming bar is returned but never
        written, or a half-built candle would be cached and reused as final.
        """
        stream = getattr(self.feed, "stream", None)
        if not (cfg.USE_WEBSOCKET and stream and stream.connected):
            return None
        if stream.is_stale():
            logger.warning("[Store] Stream is stale - falling back to REST for %s", symbol)
            return None
        if timeframe != cfg.TIMEFRAME:
            return None            # the stream only builds the scan timeframe

        builder = stream.builders.get(symbol)
        if builder is None:
            return None
        partial = builder.partial_times() if hasattr(builder, "partial_times") else set()
        partial = set(partial) | self._rest_wins.get((symbol, timeframe), set())
        self._partial[(symbol, timeframe)] = partial
        completed = builder.frame(include_forming=False)
        if partial and not completed.empty:
            completed = completed[~completed["timestamp"].isin(partial)]
        if not completed.empty:
            # Persist only bars not written yet (was: every bar, every scan).
            done = self._persisted.get((symbol, timeframe))
            new = completed if done is None else completed[completed["timestamp"] > done]
            if not new.empty:
                if self._defer:
                    self._pending.append((symbol, timeframe, new.copy()))
                else:
                    self.write(symbol, timeframe, new)
                self._persisted[(symbol, timeframe)] = new["timestamp"].max()
                key = (symbol, timeframe)
                if key in self._mem:
                    self._mem[key] = self._splice(symbol, timeframe, self._mem[key], new).tail(2000).reset_index(drop=True)
        frame = builder.frame(include_forming=True)
        if partial and not frame.empty:
            frame = frame[~frame["timestamp"].isin(partial)].reset_index(drop=True)
        return frame if not frame.empty else None

    async def refresh_open_bar(self, symbols: List[str], timeframe: str = None) -> Dict:
        """
        Opening-bar fix (user 26 Dec 2026). The stream misses part of the 09:15
        opening burst even when it joined on time, so the store's 09:15 bar
        could differ from the exchange's (TRENT 22 Dec low 3234.2 vs 3226.0 ->
        ADX 20.2 instead of 16.9 the next morning; SHREECEM 17 Dec high ->
        false sweep). Run after the open: fetch today's closed bars from REST
        and overwrite the store's 09:15 bar; from then on that bar is served
        from the store, never the stream. Any failure keeps today's behaviour.
        """
        from datetime import datetime as _dt, time as _time
        timeframe = timeframe or cfg.TIMEFRAME
        today = now_naive().date()
        open_ts = pd.Timestamp(_dt.combine(today, _time(*SESSION_OPEN)))
        out = {"checked": 0, "fixed": 0, "same": 0, "failed": 0, "changed": []}
        for sym in symbols:
            key = (sym, timeframe)
            try:
                fresh = await self.feed.get_historical(sym, timeframe, 10,
                                                       use_futures=cfg.signal_use_futures,
                                                       from_date=today)
                self.api_calls_made += 1
                fresh = closed_only(fresh, timeframe)
                if fresh is None or len(fresh) == 0:
                    out["failed"] += 1
                    continue
                f = fresh.copy()
                f["timestamp"] = pd.to_datetime(f["timestamp"])
                try:
                    f["timestamp"] = f["timestamp"].dt.tz_localize(None)
                except TypeError:
                    pass
                row = f[f["timestamp"] == open_ts]
                if row.empty:
                    out["failed"] += 1
                    continue
                out["checked"] += 1
                new = row.iloc[0]
                old = None
                mem = self._mem.get(key)
                if mem is not None and len(mem):
                    hit = mem[pd.to_datetime(mem["timestamp"]) == open_ts]
                    if len(hit):
                        old = hit.iloc[0]
                stream = getattr(self.feed, "stream", None)
                b = getattr(stream, "builders", {}).get(sym) if stream else None
                if b is not None:
                    try:
                        sf = b.frame(include_forming=False)
                        sh = sf[pd.to_datetime(sf["timestamp"]) == open_ts]
                        if len(sh):
                            old = sh.iloc[0]
                    except Exception:
                        pass
                diff = None
                if old is not None:
                    diff = {k: (round(float(old[k]), 2), round(float(new[k]), 2))
                            for k in ("open", "high", "low", "close")
                            if abs(float(old[k]) - float(new[k])) > 1e-6}
                self.write(sym, timeframe, row)
                self._rest_wins.setdefault(key, set()).add(open_ts)
                if mem is not None:
                    rest = mem[pd.to_datetime(mem["timestamp"]) != open_ts]
                    self._mem[key] = (pd.concat([rest, row], ignore_index=True)
                                        .sort_values("timestamp").reset_index(drop=True))
                if diff:
                    out["fixed"] += 1
                    if len(out["changed"]) < 15:
                        out["changed"].append({"symbol": sym, **{k: f"{a}->{b}" for k, (a, b) in diff.items()}})
                else:
                    out["same"] += 1
            except Exception as exc:
                out["failed"] += 1
                logger.debug("[Store] open-bar refresh %s failed: %s", sym, exc)
        logger.info("[Store] 09:15 bar refresh: %d checked, %d corrected, %d same, %d failed",
                    out["checked"], out["fixed"], out["same"], out["failed"])
        return out

    def defer_writes(self, on: bool) -> None:
        self._defer = bool(on)

    def flush(self) -> int:
        """Write every queued stream bar in a single session. Returns rows inserted."""
        items, self._pending = self._pending, []
        if not items:
            return 0
        try:
            return self._write_many(items)
        except Exception as exc:
            # Fall back to the per-symbol path (handles the constraint-clash wipe).
            logger.warning("[Store] Batch write failed (%s) - writing per symbol",
                           str(exc).splitlines()[0][:120])
            n = 0
            for sym, tf, df in items:
                try:
                    n += self.write(sym, tf, df)
                except Exception as exc2:
                    logger.error("[Store] %s %s write failed: %s", sym, tf, exc2)
            return n

    @staticmethod
    def _write_many(items) -> int:
        frames = []
        for sym, tf, df in items:
            df = session_only(df)
            if df is None or df.empty:
                continue
            df = df.copy()
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            try:
                df["timestamp"] = df["timestamp"].dt.tz_localize(None)
            except TypeError:
                pass
            frames.append((sym, tf, df))
        if not frames:
            return 0
        written = 0
        tmin = min(df["timestamp"].min() for _s, _t, df in frames).to_pydatetime()
        syms = sorted({s for s, _t, _d in frames})
        tfs = sorted({t for _s, t, _d in frames})
        with session_scope() as db:
            existing = {
                (r[0], r[1], r[2]) for r in
                db.query(Candle.symbol, Candle.timeframe, Candle.timestamp)
                  .filter(Candle.symbol.in_(syms), Candle.timeframe.in_(tfs),
                          Candle.timestamp >= tmin).all()
            }
            new_rows = []
            for sym, tf, df in frames:
                for row in df.itertuples(index=False):
                    ts = pd.Timestamp(row.timestamp).to_pydatetime()
                    vals = {"open": float(row.open), "high": float(row.high),
                            "low": float(row.low), "close": float(row.close),
                            "volume": float(row.volume)}
                    if (sym, tf, ts) in existing:
                        (db.query(Candle)
                           .filter(and_(Candle.symbol == sym, Candle.timeframe == tf,
                                        Candle.timestamp == ts))
                           .update(vals, synchronize_session=False))
                    else:
                        existing.add((sym, tf, ts))
                        new_rows.append(dict(symbol=sym, timeframe=tf, timestamp=ts, **vals))
            if new_rows:
                from sqlalchemy import insert
                db.execute(insert(Candle), new_rows)      # one executemany
                written = len(new_rows)
        return written

    def _needs_refresh(self, last_ts, timeframe: str) -> bool:
        """A closed bar is final. Only fetch when a new one should exist."""
        if last_ts is None:
            return True
        minutes = TF_MINUTES.get(timeframe, 5)
        age = (now_naive() - last_ts).total_seconds() / 60
        if age < minutes:
            return False
        # Market shut and we already hold the last bar of the session.
        if not MarketClock.is_market_open() and last_ts.date() == now_naive().date():
            return False
        return True

    @staticmethod
    def _days_for(timeframe: str, bars: int) -> int:
        per_day = BARS_PER_SESSION.get(timeframe, 75)
        return max(7, int(bars / per_day * 1.8) + 3)

    # ------------------------------------------------------------------ #
    def _cached_read(self, symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
        key = (symbol, timeframe)
        mem = self._mem.get(key)
        # Re-read only when the cache is missing, or short while the database
        # may hold more (a read that came back short means it holds no more).
        if mem is None or (len(mem) < bars * 0.9 and key not in self._short):
            want = max(bars, 500)
            mem = self.read(symbol, timeframe, want)
            self._mem[key] = mem
            if len(mem) < want:
                self._short.add(key)
            else:
                self._short.discard(key)
        return mem.tail(bars).reset_index(drop=True)

    @staticmethod
    def read(symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
        with session_scope() as db:
            rows = (db.query(Candle)
                      .filter(Candle.symbol == symbol, Candle.timeframe == timeframe)
                      .order_by(Candle.timestamp.desc())
                      .limit(bars)
                      .all())
        if not rows:
            return pd.DataFrame(columns=REQUIRED_COLUMNS)
        frame = pd.DataFrame([{
            "timestamp": r.timestamp, "open": r.open, "high": r.high,
            "low": r.low, "close": r.close, "volume": r.volume,
        } for r in reversed(rows)])
        return frame.reset_index(drop=True)

    @staticmethod
    def write(symbol: str, timeframe: str, df: pd.DataFrame) -> int:
        """
        Upsert. The most recent stored bar is always rewritten because it may
        have been mid-formation when we last saw it.

        Timestamps are normalised to naive IST before comparison or insert. A
        feed that hands over timezone-aware datetimes would otherwise defeat
        the duplicate check (aware never equals naive) and then hit the unique
        constraint. If a constraint violation still occurs - e.g. rows written
        by an older version with a different timezone convention - the store
        wipes that symbol/timeframe and rewrites it fresh: candles are a cache
        of exchange data, so discarding and refetching is always safe.
        """
        df = session_only(df)
        if df is None or df.empty:
            return 0
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        try:
            df["timestamp"] = df["timestamp"].dt.tz_localize(None)
        except TypeError:
            pass          # already naive
        try:
            return CandleStore._write_rows(symbol, timeframe, df)
        except Exception as exc:
            if "unique" not in str(exc).lower() and "duplicate" not in str(exc).lower():
                raise
            logger.warning(
                "[Store] %s %s: constraint clash with rows from an older "
                "timestamp convention - wiping and rewriting this cache (%s)",
                symbol, timeframe, str(exc).splitlines()[0][:90])
            with session_scope() as db:
                db.query(Candle).filter(Candle.symbol == symbol,
                                        Candle.timeframe == timeframe
                                        ).delete(synchronize_session=False)
            return CandleStore._write_rows(symbol, timeframe, df)

    @staticmethod
    def _write_rows(symbol: str, timeframe: str, df: pd.DataFrame) -> int:
        written = 0
        with session_scope() as db:
            existing = {
                r[0] for r in db.query(Candle.timestamp)
                                .filter(Candle.symbol == symbol,
                                        Candle.timeframe == timeframe,
                                        Candle.timestamp >= df["timestamp"].min())
                                .all()
            }
            for row in df.itertuples(index=False):
                ts = pd.Timestamp(row.timestamp).to_pydatetime()
                if ts in existing:
                    (db.query(Candle)
                       .filter(and_(Candle.symbol == symbol,
                                    Candle.timeframe == timeframe,
                                    Candle.timestamp == ts))
                       .update({"open": float(row.open), "high": float(row.high),
                                "low": float(row.low), "close": float(row.close),
                                "volume": float(row.volume)}, synchronize_session=False))
                else:
                    db.add(Candle(symbol=symbol, timeframe=timeframe, timestamp=ts,
                                  open=float(row.open), high=float(row.high),
                                  low=float(row.low), close=float(row.close),
                                  volume=float(row.volume)))
                    written += 1
        return written

    # ------------------------------------------------------------------ #
    @staticmethod
    def resample(df: pd.DataFrame, to_timeframe: str,
                 session_start: str = "09:15") -> pd.DataFrame:
        """
        Build higher-timeframe bars from lower-timeframe ones.

        This is where the API savings actually come from - no separate 15m
        request per symbol per cycle. It also removes a class of bug: fetched 5m
        and 15m series can disagree at the boundary, and then the HTF filter is
        judging a slightly different market than the trigger.

        Bars are anchored to the 09:15 open so a 15-minute bar covers
        09:15-09:30, not 09:00-09:15.
        """
        if df is None or df.empty:
            return pd.DataFrame(columns=REQUIRED_COLUMNS)

        minutes = TF_MINUTES.get(to_timeframe)
        if not minutes:
            raise ValueError(f"Cannot resample to '{to_timeframe}'")

        work = df.copy()
        work["timestamp"] = pd.to_datetime(work["timestamp"])
        work = work.set_index("timestamp").sort_index()

        first_day = work.index[0].normalize()
        hh, mm = (int(x) for x in session_start.split(":"))
        origin = first_day + pd.Timedelta(hours=hh, minutes=mm)

        agg = work.resample(f"{minutes}min", origin=origin, label="left", closed="left").agg(
            open=("open", "first"), high=("high", "max"),
            low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))

        agg = agg.dropna(subset=["open", "high", "low", "close"])

        # Drop a leading partial bucket. If the stored history starts at 10:05,
        # the 10:00-10:15 bucket holds only two of its three source bars and is
        # not a valid 15-minute candle. The trailing bucket is left in place -
        # that one is the bar currently forming, and its close is the live price.
        if len(agg) and agg.index[0] < work.index[0]:
            agg = agg.iloc[1:]

        agg = agg.reset_index().rename(columns={"index": "timestamp"})
        if "timestamp" not in agg.columns:
            agg = agg.rename(columns={agg.columns[0]: "timestamp"})
        return agg[REQUIRED_COLUMNS].reset_index(drop=True)

    # ------------------------------------------------------------------ #
    async def backfill(self, symbols: List[str], timeframe: str = None,
                       bars: int = None) -> Dict[str, int]:
        """
        Pre-market bulk load. Run once before the open so the first scan of the
        day isn't competing with live trading for the rate limit.
        """
        self._mem.clear()
        self._short.clear()
        timeframe = timeframe or cfg.TIMEFRAME
        bars = bars or cfg.HISTORY_BARS
        result = {}
        for symbol in symbols:
            try:
                df = await self.get(symbol, timeframe, bars)
                result[symbol] = len(df)
            except Exception as exc:
                logger.error("[Store] Backfill failed for %s: %s", symbol, exc)
                result[symbol] = 0
        total = sum(result.values())
        logger.info("[Store] Backfilled %d bars across %d symbol(s)", total, len(symbols))
        return result

    def ensure_series(self) -> None:
        """
        The candles table holds one price series per symbol. When SIGNAL_SOURCE
        changes (futures -> spot, 3 Dec 2026) the stored bars belong to the other
        series and would splice a basis jump into every chart, so they are
        dropped once and rebuilt from Kite. The current series is remembered in
        the table itself as a marker row.
        """
        want = "futures" if cfg.signal_use_futures else "spot"
        marker = "__series__"
        with session_scope() as db:
            row = db.query(Candle).filter(Candle.symbol == marker).first()
            have = row.timeframe if row is not None else "futures"
            if have == want:
                return
            n = db.query(Candle).delete(synchronize_session=False)
            db.add(Candle(symbol=marker, timeframe=want, timestamp=datetime(2100, 1, 1, 12, 0),  # session hours: retention keeps it
                          open=0, high=0, low=0, close=0, volume=0))
        self._mem.clear()
        self._persisted.clear()
        self._short.clear()
        logger.warning("[Store] Candle series switched %s -> %s: %d stored bars dropped, "
                       "history is reloaded from Kite", have, want, n)

    def stats(self) -> Dict:
        total = self.api_calls_made + self.api_calls_saved
        with session_scope() as db:
            stored = db.query(Candle).count()
        return {
            "candles_stored": stored,
            "api_calls_made": self.api_calls_made,
            "api_calls_saved": self.api_calls_saved,
            "hit_rate_pct": round(self.api_calls_saved / total * 100, 1) if total else 0.0,
        }

    @staticmethod
    def prune(keep_days: int = 30) -> int:
        """Old intraday bars are dead weight. Keep the window the filters need."""
        cutoff = now_naive() - timedelta(days=keep_days)
        with session_scope() as db:
            deleted = (db.query(Candle)
                         .filter(Candle.timestamp < cutoff)
                         .delete(synchronize_session=False))
        if deleted:
            logger.info("[Store] Pruned %d candle(s) older than %d days", deleted, keep_days)
        return deleted
