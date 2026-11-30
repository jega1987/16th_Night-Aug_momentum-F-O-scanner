"""
Market-regime gates for live signals (29 Nov 2026, user OK; 1-year Dhan
backtest preset 'vixcombo'):

  * VIX gate   - skip the day when INDIA VIX (previous session's close) ranks
                 below the Nth percentile of the prior 120 sessions. Quiet
                 markets make squeeze breakouts fizzle.
                 15m: VIX_PCT_MIN_15M (25), One Hour: VIX_PCT_MIN_1H (25).
  * Trend gate - the stock's (or index's) N-day close-to-close return up to
                 the last completed session must agree with the trade:
                 CALL only if > 0, PUT only if < 0.
                 15m: TREND_DAYS_15M (60), One Hour: TREND_DAYS_1H (0 = off).

Both are causal and match backtest.py (VixState / BT_TSMOM_DAYS): only
sessions before today are used. Daily closes come from the live feed (spot,
fetched once per day and cached) with hist_candles '1d' as the fallback.
Missing data never blocks a trade - the gate passes and logs a warning,
exactly as the backtest does when it has no value.
"""
import logging
from datetime import date
from typing import Dict, Optional

import pandas as pd

from clock import now_naive
from config import cfg

logger = logging.getLogger(__name__)

VIX_SYMBOL = "INDIA VIX"
VIX_LOOKBACK = 120          # sessions, including the one being ranked
VIX_MIN_PERIODS = 40


def _to_dates_closes(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or len(df) == 0 or "close" not in df:
        return None
    ts = pd.to_datetime(df["timestamp"])
    try:
        ts = ts.dt.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    out = pd.DataFrame({"date": ts.dt.date, "close": df["close"].astype(float).values})
    out = out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return out


def _hist_daily(symbol: str) -> Optional[pd.DataFrame]:
    """hist_candles '1d' (Dhan/Kite backfill) - the fallback source."""
    try:
        from sqlalchemy import text
        from database import engine
        with engine.connect() as conn:
            df = pd.read_sql(text("SELECT timestamp, close FROM hist_candles WHERE symbol = :s "
                                  "AND timeframe = '1d' ORDER BY timestamp DESC LIMIT 400"),
                             conn, params={"s": symbol})
        return _to_dates_closes(df)
    except Exception as exc:
        logger.debug("[Regime] hist_candles read failed for %s: %s", symbol, exc)
        return None


def vix_percentile(closes: pd.Series) -> Optional[float]:
    """Last close ranked against the previous ones in the window (0-100)."""
    w = closes.astype(float).tail(VIX_LOOKBACK).values
    if len(w) < VIX_MIN_PERIODS:
        return None
    return float((w[:-1] < w[-1]).mean() * 100)


def trend_return(closes: pd.Series, days: int) -> Optional[float]:
    c = closes.astype(float).values
    if days <= 0 or len(c) < days + 1 or c[-1 - days] <= 0:
        return None
    return float(c[-1] / c[-1 - days] - 1)


class RegimeGate:
    def __init__(self, feed):
        self.feed = feed
        self._day: Optional[date] = None
        self._daily: Dict[str, Optional[pd.DataFrame]] = {}
        self._vix_pct: Optional[float] = None
        self._vix_level: Optional[float] = None
        self._vix_loaded = False

    # ------------------------------------------------------------------ #
    def _roll(self) -> date:
        today = now_naive().date()
        if self._day != today:
            self._day, self._daily, self._vix_loaded = today, {}, False
            self._vix_pct = self._vix_level = None
        return today

    async def _closes(self, symbol: str, bars: int) -> Optional[pd.DataFrame]:
        """Daily closes of completed sessions (before today)."""
        today = self._roll()
        if symbol in self._daily:
            return self._daily[symbol]
        d = None
        try:
            raw = await self.feed.get_historical(symbol, "1d", bars, use_futures=False)
            d = _to_dates_closes(raw)
        except Exception as exc:
            logger.info("[Regime] %s daily candles from feed failed (%s) - trying hist_candles",
                        symbol, exc)
        if d is not None:
            d = d[d["date"] < today].reset_index(drop=True)
        if d is None or len(d) < bars * 0.6:
            h = _hist_daily(symbol)
            if h is not None:
                h = h[h["date"] < today].reset_index(drop=True)
                if d is None or len(h) > len(d):
                    d = h
        self._daily[symbol] = d
        return d

    async def vix(self) -> Optional[float]:
        self._roll()
        if not self._vix_loaded:
            self._vix_loaded = True
            d = await self._closes(VIX_SYMBOL, VIX_LOOKBACK + 10)
            if d is not None and len(d):
                self._vix_pct = vix_percentile(d["close"])
                self._vix_level = float(d["close"].iloc[-1])
                logger.info("[Regime] INDIA VIX %s (prev close %s) = %s percentile of %d sessions",
                            self._day, round(self._vix_level, 2),
                            None if self._vix_pct is None else round(self._vix_pct, 1),
                            min(len(d), VIX_LOOKBACK))
            else:
                logger.warning("[Regime] No INDIA VIX daily data - VIX gate passes today")
        return self._vix_pct

    # ------------------------------------------------------------------ #
    async def check(self, symbol: str, direction: str, one_hour: bool) -> Optional[str]:
        """Rejection reason, or None when the trade may go ahead."""
        # Dashboard switches (filter_toggles) decide on/off; config gives the
        # level, with 25 / 60 when a switch turns on a gate config has at 0.
        import filter_toggles
        sw = filter_toggles.state("1h" if one_hour else "15m")
        vmin = (cfg.VIX_PCT_MIN_1H if one_hour else cfg.VIX_PCT_MIN_15M) or 25.0
        if sw["vix"]:
            p = await self.vix()
            if p is not None and p < vmin:
                return (f"VIX regime: INDIA VIX {self._vix_level:.2f} is at the {p:.0f}th "
                        f"percentile of 120 sessions (< {vmin:.0f}) - quiet market")
        days = (cfg.TREND_DAYS_1H if one_hour else cfg.TREND_DAYS_15M) or 60
        if sw["trend60"]:
            d = await self._closes(symbol, days + 15)
            r = trend_return(d["close"], days) if d is not None else None
            if r is None:
                logger.warning("[Regime] %s: no %d-day daily history - trend gate passes",
                               symbol, days)
            elif (direction == "LONG" and r <= 0) or (direction == "SHORT" and r >= 0):
                return (f"{days}-day trend against entry: {symbol} {r * 100:+.1f}% over "
                        f"{days} sessions, signal {direction}")
        return None
