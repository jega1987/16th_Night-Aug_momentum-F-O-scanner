"""
Backtest of the live squeeze strategy on the stored history (hist_candles).

    python backtest.py                     # all symbols, current Railway settings
    python backtest.py --symbols "TCS,INFY" --days 120
    python backtest.py --label adx25 --set EQ_ADX_THRESHOLD=25

It replays 5-minute candles through the SAME code the live scanner uses
(FilterEngine.apply_all, SignalEngine._stop_distance, the positional exit
rules), so a result here describes the deployed logic, not a re-implementation.

How a signal is formed (hybrid mode, SQUEEZE_TIMEFRAME=15m):
  - completed 15-minute bars are built from the 5-minute ones; a squeeze is a
    run of at least MIN_SQUEEZE_BARS of them;
  - a CLOSED 5-minute bar closing outside the 15-minute squeeze range is a
    candidate; the full live filter stack decides;
  - entry = next 5-minute bar's open (the live scanner enters at the live price
    just after the bar closes); the live slip / back-inside checks apply.

How a trade is managed (positional mode):
  - stop = widest of the live stop candidates incl. 1.5 x hourly ATR; targets
    at TARGET_R_MULTS x stop; scale-out SCALE_OUT; stop to breakeven at TP1,
    to TP1 at TP2;
  - Supertrend(ST_PERIOD, ST_MULT) on 15-minute bars trails the stop and
    exits on a flip;
  - time stop at POS_EXIT_TIME on the POS_MAX_HOLD_DAYS-th trading day after
    entry;
  - inside one 5-minute bar, a stop touch is assumed to happen before a
    target touch (conservative); a gap through the stop fills at the open.
  - portfolio caps (MAX_SIGNALS_PER_DAY, MAX_OPEN_POSITIONS) applied in time
    order, highest composite first within a scan.

Known differences from live, reported in the output:
  - history is spot: OI is unknown (scored neutral 0.5) and index spot has
    no volume (the volume check is neutral for indices, as in live);
  - the option-expiry exit is not simulated (expiry dates of past contracts
    are not in the data);
  - results are in R (multiples of the initial stop), before option effects.
"""
import argparse
import json
import logging
import math
import os
import sys
import time as _time
import uuid
from datetime import datetime, time, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                    format="%(asctime)s %(levelname)-7s backtest  %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("backtest")


def _apply_overrides(pairs: List[str]) -> Dict[str, str]:
    """--set KEY=VALUE pairs become environment variables before config loads."""
    out = {}
    for p in pairs or []:
        if "=" in p:
            k, v = p.split("=", 1)
            os.environ[k.strip()] = v.strip()
            out[k.strip()] = v.strip()
    return out


# --------------------------------------------------------------------------- #
def load_series(engine, symbol: str, timeframe: str, days: int) -> pd.DataFrame:
    q = ("SELECT timestamp, open, high, low, close, volume, oi FROM hist_candles "
         "WHERE symbol = :s AND timeframe = :t AND timestamp >= :since ORDER BY timestamp")
    from sqlalchemy import text
    since = datetime.now() - timedelta(days=days + 5)
    with engine.connect() as conn:
        df = pd.read_sql(text(q), conn, params={"s": symbol, "t": timeframe, "since": since})
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[(df["timestamp"].dt.time >= time(9, 15)) & (df["timestamp"].dt.time < time(15, 30))]
    return df.drop_duplicates("timestamp").reset_index(drop=True)


def list_symbols(engine) -> List[str]:
    from sqlalchemy import text
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT DISTINCT symbol FROM hist_candles WHERE timeframe = '5m' "
            "AND symbol NOT LIKE '%::FUT'")).fetchall()
    return sorted(r[0] for r in rows if r[0] != "INDIA VIX")


# --------------------------------------------------------------------------- #
class MarketState:
    """
    NIFTY 50 context at any 5-minute bar close, causal:
      trend - +1/-1: last completed 15m close above/below its 20-EMA
      adx   - 15m ADX(14) of that bar
      day   - +1/-1/0: last 5m close vs today's open
    Used by the BT_MKT_FILTER / BT_DAY_FILTER experiments.
    """

    def __init__(self, d5: pd.DataFrame, store):
        from indicators import adx, ema
        d5 = d5.reset_index(drop=True)
        q = store.resample(d5, "15m").reset_index(drop=True)
        self.q_done = (pd.to_datetime(q["timestamp"]) + pd.Timedelta(minutes=15)).values
        self.q_trend = np.sign(q["close"].values - ema(q["close"], 20).values)
        self.q_adx = adx(q, 14).values
        ts = pd.to_datetime(d5["timestamp"])
        self.b_done = (ts + pd.Timedelta(minutes=5)).values
        self.b_close = d5["close"].values
        day_open = d5.groupby(ts.dt.date)["open"].transform("first").values
        self.b_day = np.sign(self.b_close - day_open)
        # 12 Dec: NIFTY 1-hour Supertrend(10,3) direction on completed 1h bars
        from indicators import supertrend
        h = store.resample(d5, "60m").reset_index(drop=True)
        self.h_done = (pd.to_datetime(h["timestamp"]) + pd.Timedelta(minutes=60)).values
        self.h_st = supertrend(h, 10, 3.0)[1].values if len(h) > 20 else np.zeros(len(h))
        self.daily_trend = {}          # date -> +1/-1 (prior daily close vs its EMA20)

    def set_daily(self, d1: pd.DataFrame):
        from indicators import ema
        d1 = d1.sort_values("timestamp").reset_index(drop=True)
        tr = np.sign(d1["close"].values - ema(d1["close"], 20).values)
        dates = pd.to_datetime(d1["timestamp"]).dt.date.values
        # trend known after that day's close -> applies to the NEXT session
        self.d_dates, self.d_tr = dates, tr

    def at(self, close_ts) -> Dict:
        j = np.searchsorted(self.q_done, close_ts, side="right") - 1
        k = np.searchsorted(self.b_done, close_ts, side="right") - 1
        h = np.searchsorted(self.h_done, close_ts, side="right") - 1
        d = 0
        if getattr(self, "d_dates", None) is not None:
            day = pd.Timestamp(close_ts).date()
            n = np.searchsorted(self.d_dates, day, side="left") - 1     # last session before today
            d = int(self.d_tr[n]) if n >= 0 and not np.isnan(self.d_tr[n]) else 0
        return {"trend": int(self.q_trend[j]) if j >= 0 else 0,
                "adx": float(self.q_adx[j]) if j >= 0 else 0.0,
                "day": int(self.b_day[k]) if k >= 0 else 0,
                "st1h": int(self.h_st[h]) if h >= 0 else 0,
                "ema20d": d}


MARKET: Optional[MarketState] = None


class SectorIndexState:
    """
    Live sector_trend rule, causal: the stock's NSE sector index on its last
    completed 15m bar - above its 15m EMA20 AND above today's open = +1,
    below both = -1, else 0. Stocks without an index (or no data) = 0.
    """

    def __init__(self, frames: Dict[str, pd.DataFrame], symbol_index: Dict[str, str]):
        from indicators import ema
        self.idx = {}
        for name, q in frames.items():
            q = q.sort_values("timestamp").reset_index(drop=True)
            ts = pd.to_datetime(q["timestamp"])
            day_open = q.groupby(ts.dt.date)["open"].transform("first").values
            c = q["close"].values
            e = ema(q["close"], 20).values
            tr = np.where((c > e) & (c > day_open), 1, np.where((c < e) & (c < day_open), -1, 0))
            self.idx[name] = ((ts + pd.Timedelta(minutes=15)).values, tr)
        self.map = symbol_index

    def trend(self, symbol: str, close_ts) -> int:
        name = self.map.get(symbol)
        if not name or name not in self.idx:
            return 0
        done, tr = self.idx[name]
        j = np.searchsorted(done, close_ts, side="right") - 1
        return int(tr[j]) if j >= 0 else 0


SECTOR_IDX: Optional[SectorIndexState] = None


class VixState:
    """
    INDIA VIX regime, causal: the previous session's daily close ranked
    against the prior 120 sessions (0-100 percentile).
    """

    def __init__(self, daily: pd.DataFrame):
        d = daily.sort_values("timestamp").reset_index(drop=True)
        d["date"] = pd.to_datetime(d["timestamp"]).dt.date
        closes = d["close"].astype(float)
        pct = closes.rolling(120, min_periods=40).apply(
            lambda w: (w[:-1] < w[-1]).mean() * 100 if len(w) > 1 else np.nan, raw=True)
        # Known the next morning: shift so day D uses D-1's close.
        self.by_date = dict(zip(d["date"], pct.shift(1)))
        self.level = dict(zip(d["date"], closes.shift(1)))

    def pct(self, day) -> Optional[float]:
        v = self.by_date.get(day)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


VIX: Optional[VixState] = None
SECTOR_MAP: Dict[str, str] = {}


def squeeze_bars(store, d5: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Squeeze-timeframe bars from 5-minute bars: 15m, 60m (09:15 anchored) or 1d."""
    if tf in ("1d", "day", "daily"):
        ts = pd.to_datetime(d5["timestamp"])
        g = d5.assign(_d=ts.dt.normalize()).groupby("_d", sort=True)
        out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                    close=("close", "last"), volume=("volume", "sum")).reset_index()
        out["timestamp"] = out["_d"] + pd.Timedelta(hours=9, minutes=15)
        return out[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
    return store.resample(d5, tf).reset_index(drop=True)


_DAILY_CACHE: Dict[str, pd.DataFrame] = {}


def daily_closes(symbol: str) -> pd.DataFrame:
    """Stored daily closes (hist_candles '1d', up to 5 years): columns date, close."""
    if symbol not in _DAILY_CACHE:
        from sqlalchemy import text as _text
        from database import engine as _eng
        with _eng.connect() as conn:
            dd = pd.read_sql(_text("SELECT timestamp, close FROM hist_candles WHERE symbol = :s "
                                   "AND timeframe = '1d' ORDER BY timestamp"), conn, params={"s": symbol})
        if not dd.empty:
            dd["date"] = pd.to_datetime(dd["timestamp"]).dt.date
            dd = dd.drop_duplicates("date")[["date", "close"]].reset_index(drop=True)
            dd["close"] = dd["close"].astype(float)
        _DAILY_CACHE[symbol] = dd
    return _DAILY_CACHE[symbol]


class SymbolBacktest:
    """Signals and simulated trades for one symbol."""

    def __init__(self, symbol: str, d5: pd.DataFrame, cfg, filters, store,
                 eval_cache: Optional[Dict] = None, q15: Optional[pd.DataFrame] = None,
                 bars_by_tf: Optional[Dict] = None):
        from clock import _parse_time
        from indicators import bar_done_times
        self.eval_cache = eval_cache if eval_cache is not None else {}
        self.symbol, self.cfg, self.filters, self.store = symbol, cfg, filters, store
        self.d5 = d5.reset_index(drop=True)
        # Squeeze timeframe (BT_SQZ_TF: 15m live, 60m or 1d) and the Supertrend
        # exit timeframe (BT_ST_TF: 15m live, or "sqz" = same as the squeeze).
        bars_by_tf = bars_by_tf if bars_by_tf is not None else {}
        if q15 is not None:
            bars_by_tf.setdefault("15m", q15)

        def bars(tf):
            if tf not in bars_by_tf:
                bars_by_tf[tf] = squeeze_bars(store, self.d5, tf)
            return bars_by_tf[tf]
        self._bars = bars
        self.sqz_tf = getattr(cfg, "BT_SQZ_TF", "15m") or "15m"
        st_tf = getattr(cfg, "BT_ST_TF", "15m") or "15m"
        self.st_tf = self.sqz_tf if st_tf == "sqz" else st_tf
        self.no_time = bool(getattr(cfg, "BT_NO_TIME_RULES", False))
        self.q15 = bars(self.sqz_tf)              # the squeeze bars (name kept)
        # A squeeze bar is complete at its start + length, capped at 15:30.
        self.q15_done = bar_done_times(self.q15)
        self.qst = bars(self.st_tf)
        self.st_done = bar_done_times(self.qst)
        self.bar_close = (pd.to_datetime(self.d5["timestamp"]) + pd.Timedelta(minutes=5)).values
        self.st_jidx = np.searchsorted(self.st_done, self.bar_close, side="right") - 1
        self.sig_start = _parse_time(cfg.SIGNAL_START_TIME, time(9, 45))
        self.sig_end = _parse_time(cfg.SIGNAL_END_TIME, time(14, 15))
        self.exit_t = _parse_time(cfg.POS_EXIT_TIME, time(15, 20))
        self.trades: List[Dict] = []
        self.rejects: Dict[str, int] = {}

    # ---------------- candidate pre-filter (vectorised) ---------------- #
    def _candidates(self) -> List[int]:
        """
        5-minute bars that close outside the range of a fresh coil, for every
        detector switched on by SQUEEZE_DETECTOR. Both detectors are causal
        (rolling windows over past bars only), so the full-series result at
        bar j equals what the live scanner computes from the bars up to j.
        """
        from indicators import breakout_states, compression_setups, squeeze_range
        cfg = self.cfg
        if len(self.q15) < cfg.BB_LENGTH + cfg.MIN_SQUEEZE_BARS + 5:
            return []
        if cfg.BREAKOUT_MODE == "first_break":
            # Same function the live filter uses, run once over the whole series
            # (it is causal), so candidates match what apply_all will accept.
            self._jidx = np.searchsorted(self.q15_done, self.bar_close, side="right") - 1
            q = self.q15.reset_index(drop=True)
            elig = np.zeros(len(self.d5), dtype=bool)
            for _name, in_s, dur_s, _f in compression_setups(q, cfg):
                st = breakout_states(q, self.d5, in_s.reset_index(drop=True),
                                     dur_s.reset_index(drop=True), cfg.MIN_SQUEEZE_BARS,
                                     cfg.COIL_MEMORY_BARS, cfg.BREAKOUT_VALID_BARS,
                                     cfg.SQUEEZE_RANGE_MAX_BARS,
                                     session_rearm=bool(getattr(cfg, "SESSION_REARM", False)))
                elig |= st["eligible"].to_numpy(dtype=bool)
            stamps = pd.to_datetime(self.d5["timestamp"])
            out = []
            for i in np.flatnonzero(elig):
                if i >= len(self.d5) - 1 or self._jidx[i] < 0:
                    continue
                close_t = (stamps.iloc[i] + pd.Timedelta(minutes=5)).time()
                if self.no_time or self.sig_start <= close_t <= self.sig_end:
                    out.append(int(i))
            return out
        dets = []
        for name, in_s, dur_s, fired_s in compression_setups(self.q15, cfg):
            in_sqz, dur, fired = in_s.values, dur_s.values, fired_s.values
            last_fire = -10 ** 9
            fresh = np.zeros(len(self.q15), dtype=bool)
            for j in range(len(self.q15)):
                if fired[j]:
                    last_fire = j
                live = in_sqz[j] and dur[j] >= cfg.MIN_SQUEEZE_BARS
                fresh[j] = live or (j - last_fire) <= cfg.MAX_BARS_SINCE_FIRE
            dets.append((name, fresh, in_s.reset_index(drop=True), dur_s.reset_index(drop=True)))
        q = self.q15.reset_index(drop=True)

        # Last completed 15-minute bar for every 5-minute bar close.
        jidx = np.searchsorted(self.q15_done, self.bar_close, side="right") - 1
        self._jidx = jidx
        rng = {}
        out = []
        closes = self.d5["close"].values
        stamps = pd.to_datetime(self.d5["timestamp"])
        for i in range(len(self.d5) - 1):
            j = jidx[i]
            if j < 0:
                continue
            close_t = (stamps.iloc[i] + pd.Timedelta(minutes=5)).time()
            if not (self.sig_start <= close_t <= self.sig_end):
                continue
            for name, fresh, in_s, dur_s in dets:
                if not fresh[j]:
                    continue
                key = (name, j)
                if key not in rng:
                    rng[key] = squeeze_range(q.iloc[:j + 1], in_s.iloc[:j + 1], dur_s.iloc[:j + 1],
                                             cfg.SQUEEZE_RANGE_MAX_BARS)
                hi, lo = rng[key]
                if closes[i] > hi or closes[i] < lo:
                    out.append(i)
                    break
        return out

    # ---------------- opening-volume baseline ---------------- #
    def _baseline(self, i: int) -> Optional[float]:
        from indicators import slot_volume_baseline
        cfg = self.cfg
        if not (cfg.OPEN_VOLUME_BASELINE or getattr(cfg, "VOLUME_BASELINE_ALL_DAY", False)):
            return None
        ts = pd.Timestamp(self.d5["timestamp"].iloc[i])
        if not getattr(cfg, "VOLUME_BASELINE_ALL_DAY", False):
            hh, mm = (int(x) for x in cfg.OPEN_BASELINE_UNTIL.split(":")[:2])
            if (ts.hour, ts.minute) >= (hh, mm):
                return None
        hist = self.d5.iloc[max(0, i - 75 * (cfg.OPEN_BASELINE_DAYS + 2)):i]
        # Same function the live scanner uses.
        return slot_volume_baseline(hist, ts, cfg.OPEN_BASELINE_DAYS, cfg.OPEN_BASELINE_MIN_DAYS)

    # ---------------- stocks in play (gate 2, 13 Dec 2026) ---------------- #
    def _in_play(self, i: int) -> Optional[Dict]:
        """indicators.in_play_stats() for bar i, from the bars up to i - the
        same function and the same inputs as the live scanner's."""
        from indicators import in_play_stats
        cfg = self.cfg
        if not getattr(cfg, "IN_PLAY_FILTER", False) or cfg.is_index(self.symbol):
            return None
        sessions = max(cfg.IN_PLAY_DAYS, 15) + 3
        hist = self.d5.iloc[max(0, i - 75 * sessions):i + 1]
        return in_play_stats(hist, self.d5["timestamp"].iloc[i], cfg.IN_PLAY_DAYS, cfg.IN_PLAY_MIN_DAYS)

    # ---------------- full evaluation of one candidate ---------------- #
    def _filter_signature(self):
        c = self.cfg
        return (c.volume_mult(self.symbol), c.adx_threshold(self.symbol), c.min_composite(self.symbol),
                c.RSI_EXHAUSTION_FILTER, c.GAP_FILTER, c.OPEN_VOLUME_BASELINE,
                c.TRADING_MODE, getattr(c, "SQUEEZE_DETECTOR", "ttm"),
                getattr(c, "BOX_MAX_WIDTH_ATR", None), getattr(c, "BOX_ATR_BARS", None),
                c.BREAKOUT_MODE, c.COIL_MEMORY_BARS, c.BREAKOUT_VALID_BARS,
                getattr(c, "BT_SQZ_TF", "15m"), getattr(c, "ONE_BREAK_PER_COIL", False),
                getattr(c, "FIRST_BREAK_FULL_MEMORY", False), getattr(c, "GAP_MODE", "reject"),
                getattr(c, "SESSION_REARM", False),
                getattr(c, "SWEEP_SESSION_ONLY", False), getattr(c, "SWEEP_SKIP_OPEN", False),
                json.dumps(c.FACTOR_WEIGHTS, sort_keys=True),
                # stop placement is computed inside the cached evaluation, so every
                # setting it reads must be part of the key (2 Dec: SL-width variants
                # silently reused the default stops)
                c.POS_SL_ATR_MULT, getattr(c, "POS_SL_ATR_TIMEFRAME", "60m"), c.SL_RANGE_FRACTION,
                c.SL_HTF_ATR_MULT, getattr(c, "ATR_SL_MULT", None), getattr(c, "EQ_ATR_SL_MULT", None),
                # 7 Dec: hard-fail set varies in the daily test
                tuple(c.HARD_FAIL_FACTORS), getattr(c, "REQUIRE_INTRADAY_SQUEEZE", None),
                # 8 Dec: squeeze minimum length varies in the One Hour test
                c.MIN_SQUEEZE_BARS,
                # 13 Dec: review switches, and the coil / baseline settings they
                # sit next to, all read inside apply_all()
                c.MAX_BARS_SINCE_FIRE, c.SQUEEZE_RANGE_MAX_BARS, c.OPEN_BASELINE_UNTIL,
                c.OPEN_BASELINE_DAYS, c.OPEN_BASELINE_MIN_DAYS,
                getattr(c, "OI_SCORE_NEUTRAL", False), getattr(c, "VOLUME_BASELINE_ALL_DAY", False),
                getattr(c, "IN_PLAY_FILTER", False), getattr(c, "IN_PLAY_MIN_RVOL", None),
                getattr(c, "IN_PLAY_MIN_MOVE_ATR", None), getattr(c, "IN_PLAY_DAYS", None),
                getattr(c, "IN_PLAY_MIN_DAYS", None), getattr(c, "SQZ_MOM_MODE", "off"),
                getattr(c, "EXT_MAX_ATR", 0.0), getattr(c, "EXT_MAX_BAR_ATR", 0.0))

    def _evaluate(self, i: int) -> Optional[Dict]:
        key = (i, self._filter_signature())
        if key in self.eval_cache:
            hit = self.eval_cache[key]
            return dict(hit) if hit else None
        out = self._evaluate_uncached(i)
        self.eval_cache[key] = dict(out) if out else None
        return out

    def _evaluate_uncached(self, i: int) -> Optional[Dict]:
        from indicators import atr
        from signal_engine import SignalEngine
        cfg = self.cfg
        window = self.d5.iloc[max(0, i - cfg.SQUEEZE_HISTORY_BARS + 1):i + 1].reset_index(drop=True)
        j = self._jidx[i]
        sqz_df = self.q15.iloc[max(0, j - 199):j + 1].reset_index(drop=True)
        # The resamples don't depend on the variant being tested - share them
        # across variants through the per-symbol cache.
        ctx = self.eval_cache.get(("ctx", i))
        if ctx is None:
            ctx = {"htf": self.store.resample(window, cfg.HTF_TIMEFRAME),   # live: includes forming bar
                   "hourly": self.store.resample(window, cfg.POS_SL_ATR_TIMEFRAME)}
            self.eval_cache[("ctx", i)] = ctx
        htf = ctx["htf"]
        res = self.filters.apply_all(window, htf=htf, oi={"change_pct": 0.0},
                                     symbol=self.symbol, sqz_df=sqz_df,
                                     vol_baseline=self._baseline(i), in_play=self._in_play(i))
        if not res.passed:
            self._trace(i, "filters: " + str(res.reason), meta={k: res.meta.get(k) for k in (
                "composite", "vol_ratio", "vol_basis", "adx_value", "rsi_value", "sweep", "structure",
                "htf", "squeeze_bars", "squeeze_high", "squeeze_low", "direction", "coil_state")
                if isinstance(getattr(res, "meta", None), dict) and k in res.meta})
            import re
            key = re.sub(r"[-+]?\d[\d.,]*", "#", (res.reason or "rejected")).split(" (")[0][:48]
            self.rejects[key] = self.rejects.get(key, 0) + 1
            return None

        atr_val = float(atr(window, cfg.ATR_LENGTH).iloc[-1])
        if atr_val <= 0:
            return None
        atr_htf = float(atr(htf, cfg.ATR_LENGTH).iloc[-1]) if len(htf) >= cfg.ATR_LENGTH + 2 else None
        hourly = ctx["hourly"]
        atr_pos = float(atr(hourly, cfg.ATR_LENGTH).iloc[-1]) if len(hourly) >= cfg.ATR_LENGTH + 2 else None

        bar_close = float(window["close"].iloc[-1])
        entry = float(self.d5["open"].iloc[i + 1])
        if abs(entry - bar_close) > cfg.MAX_ENTRY_SLIP_ATR * atr_val:
            self.rejects["entry slipped > ATR"] = self.rejects.get("entry slipped > ATR", 0) + 1
            self._trace(i, "entry slipped > ATR")
            return None
        hi, lo = res.meta.get("squeeze_high"), res.meta.get("squeeze_low")
        if (res.direction == "LONG" and entry <= hi) or (res.direction == "SHORT" and entry >= lo):
            self.rejects["entry back inside range"] = self.rejects.get("entry back inside range", 0) + 1
            self._trace(i, "entry back inside range")
            return None

        setup = {"squeeze_high": hi, "squeeze_low": lo, "atr_htf": atr_htf, "atr_pos": atr_pos}
        dist, basis = SignalEngine._stop_distance(setup, entry, atr_val, self.symbol)
        if dist <= 0 or dist / entry * 100 > cfg.max_sl_pct(self.symbol):
            self.rejects["stop wider than cap"] = self.rejects.get("stop wider than cap", 0) + 1
            self._trace(i, "stop wider than cap")
            return None

        m = res.meta
        return {
            "symbol": self.symbol, "asset": m.get("asset_class"), "direction": res.direction,
            "signal_bar": str(self.d5["timestamp"].iloc[i]), "i": i,
            "entry_time": str(self.d5["timestamp"].iloc[i + 1]), "entry": entry,
            "risk": dist, "sl_basis": basis.split(" (")[0], "risk_pct": dist / entry * 100,
            "setup": m.get("setup", "ttm"),
            "composite": res.scores.get("composite"), "adx": m.get("adx_value"),
            "rsi": m.get("rsi_value"), "vol_ratio": m.get("vol_ratio"),
            "squeeze_bars": m.get("squeeze_bars"), "in_squeeze": m.get("in_squeeze"),
            "squeeze_start": m.get("squeeze_start"),
            "squeeze_width_pct": (hi - lo) / entry * 100 if hi and lo else None,
            "multi_day": (m.get("squeeze_start") or "")[:5] != pd.Timestamp(
                self.d5["timestamp"].iloc[i]).strftime("%d-%m"),
            "structure": res.scores.get("structure"), "sweep": res.scores.get("sweep"),
            "htf": res.scores.get("htf"), "hour": pd.Timestamp(self.d5["timestamp"].iloc[i]).hour,
        }

    # ---------------- trade management ---------------- #
    def _simulate(self, t: Dict) -> Dict:
        from clock import MarketClock
        from indicators import supertrend
        cfg = self.cfg
        long_side = t["direction"] == "LONG"
        sign = 1 if long_side else -1
        entry, risk = t["entry"], t["risk"]
        r1, r2, r3 = cfg.TARGET_R_MULTS
        tp1, tp2, tp3 = (entry + sign * r * risk for r in (r1, r2, r3))
        f1, f2, f3 = cfg.SCALE_OUT
        stop = entry - sign * risk
        realized, open_frac = 0.0, 1.0
        tp1_hit = tp2_hit = False
        best = entry
        entry_day = pd.Timestamp(t["entry_time"]).date()

        # Supertrend on completed bars of the exit timeframe (causal).
        st_line, st_dir = (None, None)
        if cfg.USE_SUPERTREND_EXIT and len(self.qst) > cfg.ST_PERIOD + 2:
            key = ("st", self.st_tf)
            if key not in self.eval_cache:
                line, d = supertrend(self.qst, cfg.ST_PERIOD, cfg.ST_MULT)
                self.eval_cache[key] = (line.values, d.values)
            st_line, st_dir = self.eval_cache[key]

        def leg(price):
            return (price - entry) * sign / risk

        exit_price, reason, k_exit = None, None, None
        n = len(self.d5)
        for k in range(t["i"] + 1, n):
            bar = self.d5.iloc[k]
            o, h, l, c = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
            best = max(best, h) if long_side else min(best, l)

            # 1. stop (gap through it fills at the open)
            if (long_side and o <= stop) or (not long_side and o >= stop):
                exit_price, reason, k_exit = o, ("gap through stop"), k
                break
            if (long_side and l <= stop) or (not long_side and h >= stop):
                exit_price = stop
                reason = "trail" if (tp1_hit or abs(stop - (entry - sign * risk)) > 1e-9) else "stop"
                k_exit = k
                break

            # 2. targets
            reach = (lambda p: h >= p) if long_side else (lambda p: l <= p)
            be_at = getattr(cfg, "BT_BE_AT_R", None)
            if be_at and leg(best) >= be_at:
                # stop to breakeven once the trade has gone be_at R our way
                stop = max(stop, entry) if long_side else min(stop, entry)
            if not tp1_hit and reach(tp1):
                realized += f1 * leg(tp1); open_frac -= f1; tp1_hit = True
                if cfg.MOVE_SL_TO_BE_AFTER_TP1:
                    stop = entry if not long_side and entry < stop or long_side and entry > stop else stop
            if tp1_hit and not tp2_hit and reach(tp2):
                realized += f2 * leg(tp2); open_frac -= f2; tp2_hit = True
                stop = max(stop, tp1) if long_side else min(stop, tp1)
            if reach(tp3):
                exit_price, reason, k_exit = tp3, "tp3", k
                break

            # 3. at an exit-timeframe bar completion: trail / flip
            close_ts = pd.Timestamp(bar["timestamp"]) + pd.Timedelta(minutes=5)
            trail_ok = not getattr(cfg, "BT_TRAIL_AFTER_TP1", False) or tp1_hit
            if st_dir is not None and trail_ok:
                j = self.st_jidx[k]
                if j >= 0 and pd.Timestamp(self.st_done[j]) == close_ts:
                    sd, sl_ = int(st_dir[j]), float(st_line[j])
                    if (long_side and sd == -1) or (not long_side and sd == 1):
                        exit_price, reason, k_exit = c, "supertrend flip", k
                        break
                    stop = max(stop, sl_) if long_side else min(stop, sl_)

            # 4. time stop (and the experimental same-day exit)
            held = MarketClock.trading_days_between(entry_day, close_ts.date())
            at_bell = close_ts.time() >= self.exit_t
            # Live rule 25 Nov (both tracks): no T1 by 15:20 on the signal day -> close.
            if getattr(cfg, "BT_EXIT_SAMEDAY_NO_T1", False) and not tp1_hit and (held > 0 or at_bell):
                exit_price, reason, k_exit = c, "same-day close (no T1)", k
                break
            if self.no_time:
                continue
            if getattr(cfg, "BT_EXIT_EOD", False) and at_bell:
                exit_price, reason, k_exit = c, "eod square-off", k
                break
            if held > cfg.POS_MAX_HOLD_DAYS or (held == cfg.POS_MAX_HOLD_DAYS and at_bell):
                exit_price, reason, k_exit = c, "time stop", k
                break

        if exit_price is None:
            k_exit = n - 1
            exit_price, reason = float(self.d5["close"].iloc[-1]), "end of data"

        realized += open_frac * leg(exit_price)
        cost_r = 2 * cfg.COST_PCT_PER_SIDE * entry / risk
        t.update({
            "exit_time": str(self.d5["timestamp"].iloc[k_exit]), "exit_price": exit_price,
            "exit_reason": reason, "tp1_hit": tp1_hit, "tp2_hit": tp2_hit,
            "r": realized - cost_r, "mfe_r": leg(best), "bars_held": k_exit - t["i"],
        })
        return t

    def _gate(self, i: int, t: Dict) -> Optional[str]:
        """Experimental entry gates (BT_* flags); None = allowed."""
        cfg = self.cfg
        want = 1 if t["direction"] == "LONG" else -1
        close_ts = self.bar_close[i]
        # 2 Dec: later first-signal time, for both tracks (One Hour has no time rules).
        mst = getattr(cfg, "BT_MIN_SIGNAL_TIME", None)
        if mst:
            from clock import _parse_time
        if mst and pd.Timestamp(close_ts).time() < _parse_time(mst, time(9, 20)):
            return "before BT_MIN_SIGNAL_TIME"
        # 7 Dec: one side only (box LONG-only test).
        only = getattr(cfg, "BT_ONLY_SIDE", None)
        if only and t["direction"] != only:
            return "BT_ONLY_SIDE"
        if MARKET is not None:
            m = MARKET.at(close_ts)
            t["mkt_trend"], t["mkt_adx"], t["mkt_day"] = m["trend"], round(m["adx"], 1), m["day"]
            side_only = getattr(cfg, "BT_MKT_SIDE", None)     # None = both sides
            if getattr(cfg, "BT_MKT_FILTER", False) and (not side_only or side_only == t["direction"]):
                if m["trend"] != want or m["adx"] <= (getattr(cfg, "BT_MKT_ADX", 20.0) or 20.0):
                    return "market filter (NIFTY trend/ADX)"
            if getattr(cfg, "BT_DAY_FILTER", False) and m["day"] != want:
                return "market filter (NIFTY vs day open)"
            # 12 Dec: NIFTY direction must agree with the trade
            mode = getattr(cfg, "BT_MKT_MODE", None)
            if mode:
                t["mkt_" + mode] = m.get(mode)
                if m.get(mode, 0) != want:
                    return f"NIFTY {mode} against entry"
        smode = getattr(cfg, "BT_SECTOR_GATE", None)     # 'against' | 'aligned'
        if smode and SECTOR_IDX is not None and t.get("asset") != "INDEX":
            st = SECTOR_IDX.trend(self.symbol, close_ts)
            t["sector_trend"] = st
            if smode == "against" and st == -want:
                return "sector against entry"
            if smode == "aligned" and st != want:
                return "sector not aligned"
        wide = getattr(cfg, "BT_WIDE_CANDLE_ATR", None)
        if wide:
            if not hasattr(self, "_atr5"):
                from indicators import atr
                self._atr5 = atr(self.d5, 14).values
            rng = float(self.d5["high"].iloc[i] - self.d5["low"].iloc[i])
            a = self._atr5[i - 1] if i > 0 else np.nan
            if a and not np.isnan(a) and rng > wide * a:
                return "wide breakout candle"
        vmin, vmax = getattr(cfg, "BT_VIX_PCT_MIN", None), getattr(cfg, "BT_VIX_PCT_MAX", None)
        if VIX is not None:
            p = VIX.pct(pd.Timestamp(close_ts).date())
            t["vix_pct"] = None if p is None else round(p, 1)
            if p is not None and ((vmin is not None and p < vmin) or (vmax is not None and p > vmax)):
                return "VIX regime"
        # 22-Nov (user idea): VWAP side and EMA20/50 trend on the squeeze TF.
        if getattr(cfg, "BT_VWAP", False):
            if not hasattr(self, "_vwap"):
                d = self.d5
                day = pd.to_datetime(d["timestamp"]).dt.date
                tp = (d["high"] + d["low"] + d["close"]) / 3.0
                vol = d["volume"].fillna(0).astype(float)
                cum_pv = (tp * vol).groupby(day).cumsum()
                cum_v = vol.groupby(day).cumsum()
                self._vwap = (cum_pv / cum_v.replace(0, np.nan)).values
            v = self._vwap[i]
            if v is not None and not np.isnan(v):       # indices have no volume: no VWAP, no gate
                c = float(self.d5["close"].iloc[i])
                t["vwap_gap_pct"] = round((c / v - 1) * 100, 2)
                if (want == 1 and c <= v) or (want == -1 and c >= v):
                    return "VWAP against entry"
        if getattr(cfg, "BT_EMA_CROSS", False) and len(self.q15) > 55:
            if not hasattr(self, "_ema_dir"):
                cl = self.q15["close"].astype(float)
                e20 = cl.ewm(span=20, adjust=False).mean()
                e50 = cl.ewm(span=50, adjust=False).mean()
                self._ema_dir = np.where(e20 > e50, 1, -1)
                self._ema_fresh = None
                n = int(getattr(cfg, "BT_EMA_FRESH_BARS", 0) or 0)
                if n:
                    flip = np.r_[False, self._ema_dir[1:] != self._ema_dir[:-1]]
                    last = np.full(len(flip), -10 ** 9)
                    k = -10 ** 9
                    for idx, f in enumerate(flip):
                        if f:
                            k = idx
                        last[idx] = k
                    self._ema_fresh = (np.arange(len(flip)) - last) <= n
            j = self._jidx[i]
            if j >= 50:
                if int(self._ema_dir[j]) != want:
                    return "EMA20/50 against entry"
                if self._ema_fresh is not None and not self._ema_fresh[j]:
                    return "no fresh EMA20/50 cross"
        # 29-Nov (user): higher-timeframe confirmation. Trade only in the
        # direction of the last COMPLETED bar of BT_HTF_TF (60m for the 15m
        # track, 1d for One Hour): ema20 = close vs EMA20, ema2050 = EMA20 vs
        # EMA50, st = Supertrend direction.
        htf_tf = getattr(cfg, "BT_HTF_TF", None)
        if htf_tf:
            if not hasattr(self, "_htf_dir"):
                from indicators import bar_done_times
                hb = self._bars(htf_tf)
                mode = getattr(cfg, "BT_HTF_MODE", "ema20") or "ema20"
                cl = hb["close"].astype(float)
                if mode == "ema2050":
                    d = np.where(cl.ewm(span=20, adjust=False).mean() > cl.ewm(span=50, adjust=False).mean(), 1, -1)
                    need = 50
                elif mode == "st":
                    from indicators import supertrend
                    d = supertrend(hb, cfg.ST_PERIOD, cfg.ST_MULT)[1].values.astype(int)
                    need = cfg.ST_PERIOD + 2
                else:
                    d = np.where(cl > cl.ewm(span=20, adjust=False).mean(), 1, -1)
                    need = 20
                self._htf_dir, self._htf_need = d, need
                self._htf_j = np.searchsorted(bar_done_times(hb), self.bar_close, side="right") - 1
            j = self._htf_j[i]
            if j >= self._htf_need and int(self._htf_dir[j]) != want:
                return f"{htf_tf} trend against entry"
        # 29-Nov (user): 200 EMA filter. CALL only above / PUT only below the
        # EMA200 of the last COMPLETED bar of BT_EMA200_TF (15m, 60m or 1d;
        # 1d uses the 5-year stored daily history).
        e200_tf = getattr(cfg, "BT_EMA200_TF", None)
        if e200_tf:
            if not hasattr(self, "_e200"):
                from indicators import bar_done_times
                if e200_tf in ("1d", "day"):
                    from sqlalchemy import text as _text
                    from database import engine as _eng
                    with _eng.connect() as conn:
                        dd = pd.read_sql(_text("SELECT timestamp, close FROM hist_candles WHERE symbol = :s "
                                               "AND timeframe = '1d' ORDER BY timestamp"),
                                         conn, params={"s": self.symbol})
                    if dd.empty:
                        self._e200, self._e200_done = np.array([]), np.array([], dtype="datetime64[ns]")
                    else:
                        dd["timestamp"] = pd.to_datetime(dd["timestamp"]).dt.normalize()
                        dd = dd.drop_duplicates("timestamp")
                        self._e200 = dd["close"].astype(float).ewm(span=200, adjust=False).mean().values
                        self._e200[:199] = np.nan
                        self._e200_done = (dd["timestamp"] + pd.Timedelta(hours=15, minutes=30)).values
                else:
                    hb = self._bars(e200_tf)
                    e = hb["close"].astype(float).ewm(span=200, adjust=False).mean().values
                    e[:199] = np.nan
                    self._e200, self._e200_done = e, bar_done_times(hb)
                self._e200_j = (np.searchsorted(self._e200_done, self.bar_close, side="right") - 1
                                if len(self._e200) else np.full(len(self.bar_close), -1))
            j = self._e200_j[i]
            if j >= 0 and not np.isnan(self._e200[j]):
                c = float(self.d5["close"].iloc[i])
                t["ema200_gap_pct"] = round((c / self._e200[j] - 1) * 100, 2)
                if (want == 1 and c <= self._e200[j]) or (want == -1 and c >= self._e200[j]):
                    return f"200 EMA ({e200_tf}) against entry"
        # 29-Nov quant momentum ideas. Daily values use closes up to the
        # previous session only (known before today's open).
        rs_n = int(getattr(cfg, "BT_RS_DAYS", 0) or 0)
        ts_n = int(getattr(cfg, "BT_TSMOM_DAYS", 0) or 0)
        if rs_n or ts_n:
            if not hasattr(self, "_d_dates"):
                dd = daily_closes(self.symbol)
                self._d_dates = np.array(dd["date"].values if len(dd) else [], dtype=object)
                self._d_close = dd["close"].values if len(dd) else np.array([])
                nd = daily_closes(getattr(cfg, "BT_RS_INDEX", "NIFTY 50"))
                self._n_map = dict(zip(nd["date"], nd["close"])) if len(nd) else {}
                self._day5_all = pd.to_datetime(self.d5["timestamp"]).dt.date.values
            day = self._day5_all[i]
            k = int(np.searchsorted(self._d_dates, day)) - 1      # last session before today
            def ret(n):
                if k - n < 0:
                    return None
                return self._d_close[k] / self._d_close[k - n] - 1
            if ts_n:
                r = ret(ts_n)
                if r is not None:
                    t["tsmom_pct"] = round(r * 100, 2)
                    if (want == 1 and r <= 0) or (want == -1 and r >= 0):
                        return f"{ts_n}-day trend against entry"
            if rs_n and self.symbol != getattr(cfg, "BT_RS_INDEX", "NIFTY 50"):
                r = ret(rs_n)
                if r is not None and k - rs_n >= 0:
                    n1, n0 = self._n_map.get(self._d_dates[k]), self._n_map.get(self._d_dates[k - rs_n])
                    if n1 and n0:
                        rs = r - (n1 / n0 - 1)
                        t["rs_pct"] = round(rs * 100, 2)
                        if (want == 1 and rs <= 0) or (want == -1 and rs >= 0):
                            return "relative strength vs NIFTY against entry"
        # Breakout thrust: candle range vs ATR and where it closes in its range.
        if getattr(cfg, "BT_THRUST", False):
            if not hasattr(self, "_atr5"):
                from indicators import atr as _atr
                self._atr5 = _atr(self.d5, 14).values
            h, l = float(self.d5["high"].iloc[i]), float(self.d5["low"].iloc[i])
            c = float(self.d5["close"].iloc[i])
            a = self._atr5[i]
            if h > l and a and not np.isnan(a):
                loc = (c - l) / (h - l) if want == 1 else (h - c) / (h - l)
                size = (h - l) / a
                t["thrust_size"], t["thrust_loc"] = round(size, 2), round(loc, 2)
                if size < getattr(cfg, "BT_THRUST_MIN_ATR", 1.0) or loc < getattr(cfg, "BT_THRUST_MIN_LOC", 0.6):
                    return "weak breakout thrust"
        # 25-Nov (INDHOTEL): the entry candle must close in the trade direction.
        if getattr(cfg, "BT_ENTRY_CANDLE_DIR", False):
            o, c = float(self.d5["open"].iloc[i]), float(self.d5["close"].iloc[i])
            if (want == 1 and c <= o) or (want == -1 and c >= o):
                return "entry candle against direction"
        # 25-Nov (INDHOTEL): once RSI was stretched (> RSI_LONG_MAX / < RSI_SHORT_MIN)
        # in the last BREAKOUT_VALID_BARS 5-min bars of this session, the
        # breakout is used up - no entry when RSI later cools.
        if getattr(cfg, "BT_STRETCH_USED", False):
            if not hasattr(self, "_rsi5"):
                from indicators import rsi as _rsi
                self._rsi5 = _rsi(self.d5["close"].astype(float), cfg.RSI_LENGTH).values
                self._day5 = pd.to_datetime(self.d5["timestamp"]).dt.date.values
            n_back = int(getattr(cfg, "BREAKOUT_VALID_BARS", 6) or 6)
            for k in range(max(0, i - n_back), i):
                if self._day5[k] != self._day5[i]:
                    continue
                r = self._rsi5[k]
                if (want == 1 and r > cfg.RSI_LONG_MAX) or (want == -1 and r < cfg.RSI_SHORT_MIN):
                    return "breakout already stretched earlier"
        if getattr(cfg, "BT_ST_ALIGN", False) and len(self.q15) > cfg.ST_PERIOD + 2:
            if not hasattr(self, "_st_dir"):
                from indicators import supertrend
                self._st_dir = supertrend(self.q15, cfg.ST_PERIOD, cfg.ST_MULT)[1].values
            j = self._jidx[i]
            if j >= 0 and int(self._st_dir[j]) != want:
                return "Supertrend against entry"
        return None

    def _trace_on(self, i: int) -> bool:
        w = os.getenv("BT_TRACE", "")
        if not w or "|" not in w:
            return False
        a, b = w.split("|", 1)
        ts = str(self.d5["timestamp"].iloc[i])[:16]
        return a <= ts <= b

    def _trace(self, i: int, what: str, **kw) -> None:
        if self._trace_on(i):
            print("TRC " + json.dumps({"sym": self.symbol, "bar": str(self.d5["timestamp"].iloc[i])[:16],
                                       "what": what, **kw}, default=str), flush=True)

    def run(self) -> List[Dict]:
        cands = self._candidates()
        if os.getenv("BT_TRACE"):
            cs = set(int(x) for x in cands)
            for k in range(len(self.d5)):
                if self._trace_on(k):
                    bar = self.d5.iloc[k]
                    self._trace(k, "bar", candidate=k in cs, o=float(bar["open"]), h=float(bar["high"]),
                                l=float(bar["low"]), c=float(bar["close"]), v=float(bar["volume"] or 0))
        busy_until = -1
        last_signal = -10 ** 9
        cooldown = 0 if self.no_time else self.cfg.COOLDOWN_BARS
        for i in cands:
            if i <= busy_until or i - last_signal < cooldown:
                self._trace(i, "skipped: in a trade / cooldown")
                continue
            t = self._evaluate(i)
            if not t:
                continue
            why = self._gate(i, t)
            if why:
                self.rejects[why] = self.rejects.get(why, 0) + 1
                self._trace(i, "gate: " + why)
                continue
            self._trace(i, "TRADE", entry=t.get("entry"), composite=t.get("composite"))
            t = self._simulate(t)
            self.trades.append(t)
            last_signal = i
            busy_until = i + t["bars_held"]
        return self.trades


# --------------------------------------------------------------------------- #
def apply_portfolio_caps(trades: List[Dict], max_per_day: int, max_open: int) -> List[Dict]:
    """Time order; within one scan, highest composite first."""
    trades = sorted(trades, key=lambda t: (t["signal_bar"], -(t["composite"] or 0)))
    taken, open_exits, per_day = [], [], {}
    from config import cfg as _cfg
    cluster_n = int(getattr(_cfg, "BT_CLUSTER_MAX", 0) or 0)
    cluster_win = pd.Timedelta(minutes=int(getattr(_cfg, "BT_CLUSTER_MINUTES", 30) or 30))
    for t in trades:
        now = t["entry_time"]
        open_exits = [e for e in open_exits if e > now]
        day = now[:10]
        if max_per_day and per_day.get(day, 0) >= max_per_day:
            continue
        if max_open and len(open_exits) >= max_open:
            continue
        day_lim = float(getattr(_cfg, "BT_DAY_LOSS_R", 0) or 0)
        week_lim = float(getattr(_cfg, "BT_WEEK_LOSS_R", 0) or 0)
        if day_lim or week_lim:
            now_ts = pd.Timestamp(now)
            d0 = now_ts.normalize(); w0 = d0 - pd.Timedelta(days=d0.weekday())
            closed_r = [(pd.Timestamp(x["exit_time"]), x["r"]) for x in taken
                        if pd.Timestamp(x["exit_time"]) <= now_ts]
            if day_lim and sum(r for e, r in closed_r if e >= d0) <= -day_lim:
                continue
            if week_lim and sum(r for e, r in closed_r if e >= w0) <= -week_lim:
                continue
        sec_max = int(getattr(_cfg, "BT_SECTOR_MAX", 0) or 0)
        if sec_max and SECTOR_MAP:
            sec = SECTOR_MAP.get(t["symbol"])
            if sec:
                same = sum(1 for x in taken if x["direction"] == t["direction"]
                           and SECTOR_MAP.get(x["symbol"]) == sec and x["exit_time"] > now)
                if same >= sec_max:
                    continue
        if cluster_n:
            now_ts = pd.Timestamp(now)
            near = sum(1 for x in taken if x["direction"] == t["direction"]
                       and now_ts - pd.Timestamp(x["entry_time"]) <= cluster_win)
            if near >= cluster_n:
                continue
        per_day[day] = per_day.get(day, 0) + 1
        open_exits.append(t["exit_time"])
        taken.append(t)
    return taken


def stats(rs: List[float]) -> Dict:
    if not rs:
        return {"n": 0}
    a = np.array(rs, dtype=float)
    wins, losses = a[a > 0], a[a <= 0]
    eq = np.cumsum(a)
    dd = float((eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]).min()) if len(a) else 0.0
    pf = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf")
    return {"n": int(len(a)), "win%": round(len(wins) / len(a) * 100, 1),
            "avgR": round(float(a.mean()), 3), "totalR": round(float(a.sum()), 1),
            "PF": round(pf, 2), "avgWinR": round(float(wins.mean()), 2) if len(wins) else 0,
            "avgLossR": round(float(losses.mean()), 2) if len(losses) else 0,
            "maxDD_R": round(dd, 1)}


def monte_carlo(rs: List[float], sims: int = 5000, seed: int = 7) -> Dict:
    """
    Bootstrap Monte Carlo on the trade results (in R): each simulation draws
    the same number of trades, with replacement, in random order. Gives the
    spread of outcomes the same edge could have produced, and of the drawdown
    and losing streaks along the way.
    """
    a = np.asarray(rs, dtype=float)
    n = len(a)
    if n < 10:
        return {"n": n, "note": "too few trades"}
    rng = np.random.default_rng(seed)
    draws = a[rng.integers(0, n, size=(sims, n))]
    total = draws.sum(axis=1)
    eq = np.cumsum(draws, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.zeros((sims, 1)), eq], axis=1), axis=1)[:, 1:]
    dd = (eq - peak).min(axis=1)
    loss = draws <= 0
    streak = np.zeros(sims, dtype=int)
    run = np.zeros(sims, dtype=int)
    for k in range(n):                      # longest losing streak per simulation
        run = np.where(loss[:, k], run + 1, 0)
        streak = np.maximum(streak, run)
    avg = draws.mean(axis=1)
    pct = lambda x, q: round(float(np.percentile(x, q)), 2)
    return {"n": n, "sims": sims,
            "avgR_p5": pct(avg, 5), "avgR_p50": pct(avg, 50), "avgR_p95": pct(avg, 95),
            "totalR_p5": pct(total, 5), "totalR_p50": pct(total, 50), "totalR_p95": pct(total, 95),
            "prob_loss%": round(float((total <= 0).mean() * 100), 1),
            "maxDD_p50": pct(dd, 50), "maxDD_p5_worst": pct(dd, 5),
            "prob_DD_worse_20R%": round(float((dd <= -20).mean() * 100), 1),
            "lose_streak_p50": int(np.percentile(streak, 50)),
            "lose_streak_p95": int(np.percentile(streak, 95))}


def breakdown(df: pd.DataFrame, col: str, bins=None, labels=None) -> Dict:
    d = df.copy()
    if bins is not None:
        d[col] = pd.cut(d[col], bins=bins, labels=labels, include_lowest=True)
    out = {}
    for k, g in d.groupby(col, observed=True):
        out[str(k)] = stats(g["r"].tolist())
    return out


def walk_forward(capped: Dict[str, List[Dict]], lookback_months: int = 2) -> Dict:
    """
    Pick, at the start of each month, the variant with the best total R over
    the previous `lookback_months`, and keep only its trades for that month.
    The result is out-of-sample: every month is traded with a choice made
    before it began. Compared with always using the first (live) variant.
    """
    months = sorted({t["entry_time"][:7] for v in capped.values() for t in v})
    if len(months) <= lookback_months:
        return {}
    names = list(capped)
    by = {n: {} for n in names}
    for n in names:
        for t in capped[n]:
            by[n].setdefault(t["entry_time"][:7], []).append(t["r"])
    chosen, oos, base = [], [], []
    for i in range(lookback_months, len(months)):
        past = months[i - lookback_months:i]
        score = {n: sum(sum(by[n].get(m, [])) for m in past) for n in names}
        pick = max(names, key=lambda n: (score[n], n == names[0]))
        m = months[i]
        chosen.append({"month": m, "pick": pick, "in_sample_R": round(score[pick], 1),
                       "month_R": round(sum(by[pick].get(m, [])), 1)})
        oos += by[pick].get(m, [])
        base += by[names[0]].get(m, [])
    return {"months": chosen, "walk_forward": stats(oos), names[0] + " (same months)": stats(base)}


def report(trades: List[Dict], label: str, notes: Dict) -> Dict:
    df = pd.DataFrame(trades)
    rep = {"label": label, "notes": notes, "overall": stats(df["r"].tolist() if len(df) else [])}
    if df.empty:
        return rep
    df["month"] = df["entry_time"].str[:7]
    half = sorted(df["entry_time"])[len(df) // 2]
    df["half"] = np.where(df["entry_time"] < half, "1st half", "2nd half")
    rep.update({
        "by_month": breakdown(df, "month"),
        "by_half": breakdown(df, "half"),
        "by_direction": breakdown(df, "direction"),
        "by_setup": breakdown(df, "setup") if "setup" in df else None,
        "by_asset": breakdown(df, "asset"),
        "by_exit": breakdown(df, "exit_reason"),
        "by_adx": breakdown(df, "adx", [0, 25, 30, 40, 100], ["<25", "25-30", "30-40", "40+"]),
        "by_rsi": breakdown(df, "rsi", [0, 25, 35, 45, 55, 65, 75, 100],
                            ["<25", "25-35", "35-45", "45-55", "55-65", "65-75", "75+"]),
        "by_vol_ratio": breakdown(df, "vol_ratio", [0, 2, 3, 5, 1000], ["<2", "2-3", "3-5", "5+"]),
        "by_squeeze_bars": breakdown(df, "squeeze_bars", [0, 8, 12, 20, 1000],
                                     ["6-8", "9-12", "13-20", "21+"]),
        "by_still_in_squeeze": breakdown(df, "in_squeeze"),
        "by_multi_day": breakdown(df, "multi_day"),
        "by_hour": breakdown(df, "hour"),
        "by_composite": breakdown(df, "composite", [0, 0.75, 0.85, 0.95, 1.01],
                                  ["<0.75", "0.75-0.85", "0.85-0.95", "0.95+"]),
        "by_sl_basis": breakdown(df, "sl_basis"),
        "tp1_hit%": round(df["tp1_hit"].mean() * 100, 1),
        "median_bars_held": int(df["bars_held"].median()),
        "avg_mfe_R": round(float(df["mfe_r"].mean()), 2),
    })
    return rep


def save_trades(engine, trades: List[Dict], run_id: str, label: str) -> None:
    if not trades:
        return
    df = pd.DataFrame(trades).drop(columns=["i"], errors="ignore")
    df.insert(0, "run_id", run_id)
    df.insert(1, "label", label)
    df["created_at"] = datetime.utcnow()
    # New result fields (e.g. "setup") need their column on an existing table.
    from sqlalchemy import inspect, text
    insp = inspect(engine)
    if insp.has_table("backtest_trades"):
        have = {c["name"] for c in insp.get_columns("backtest_trades")}
        with engine.begin() as conn:
            for col in df.columns:
                if col not in have:
                    kind = "DOUBLE PRECISION" if pd.api.types.is_float_dtype(df[col]) else "TEXT"
                    if pd.api.types.is_bool_dtype(df[col]):
                        kind = "BOOLEAN"
                    conn.execute(text(f'ALTER TABLE backtest_trades ADD COLUMN "{col}" {kind}'))
    df.to_sql("backtest_trades", engine, if_exists="append", index=False, chunksize=2000)


# --------------------------------------------------------------------------- #
# Variant sets: (name, {config attribute: value}). Values are applied to the
# loaded config for that variant only. BT_* flags exist only in the backtest.

# One Hour paper track as live (1-hour squeeze, 1-hour Supertrend, no time rules).
_ONE_HOUR = {"BT_NO_TIME_RULES": True, "BT_SQZ_TF": "60m", "BT_ST_TF": "sqz",
             "REQUIRE_INTRADAY_SQUEEZE": False}

_LIVE15 = {"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60,
           "BT_EXIT_SAMEDAY_NO_T1": True}
_LIVE1H = dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True, RSI_EXHAUSTION_FILTER=False,
               BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True)
# Daily squeeze (completed daily bars), 5-minute breakout entries 09:20-15:15,
# coil must have released within the last 2 sessions, 15m Supertrend exit.
_DAILY = {"SIGNAL_START_TIME": "09:15", "BT_SQZ_TF": "1d", "REQUIRE_INTRADAY_SQUEEZE": False,
          "COIL_MEMORY_BARS": 2, "FIRST_BREAK_FULL_MEMORY": True, "BT_VIX_PCT_MIN": 25.0,
          "BT_EXIT_SAMEDAY_NO_T1": True}

# Combined portfolios (both live tracks together): name -> variants to merge.
COMBOS = {
    "selcombo": {
        "BOTH-live": ["15m-live", "1h-live"],
        "BOTH-sc80+sector": ["15m-sc80", "1h-sector"],
        "BOTH-sc85+sector": ["15m-sc85", "1h-sector"],
        "BOTH-sc90+sector": ["15m-sc90", "1h-sector"],
    },
}

PRESETS = {
    "base": [("live-rules", {})],
    # 7-Nov: squeeze release on 15m (live) vs 1-hour vs daily bars, 5-minute
    # entries in every case. "pure" = no time-based rules: no signal window,
    # no time stop / max hold, no cooldown - entry on the breakout close and
    # exit only on stop, targets, trailing stop or Supertrend flip.
    # 14-Nov: fixes from the 30-day live review (A exits before T1, B direction
    # follows NIFTY) and the One Hour case studies (C1 wide breakout candle -
    # MANAPPURAM 13-Nov; C2 coil memory ~1 session, C3 one breakout per coil -
    # SONACOMS 9-Nov). C2/C3 also replay enough 5m bars to see the whole memory.
    "nov14": [
        ("15m-live", {}),
        ("A1-be0.75", {"BT_BE_AT_R": 0.75}),
        ("A2-t1-1.0", {"TARGET_R_MULTS": [1.0, 2.5, 4.0]}),
        ("A3-be0.75+t1-1.0", {"BT_BE_AT_R": 0.75, "TARGET_R_MULTS": [1.0, 2.5, 4.0]}),
        ("B1-nifty-trend", {"BT_MKT_FILTER": True, "BT_MKT_ADX": 0.001}),
        ("B2-nifty-trend-puts", {"BT_MKT_FILTER": True, "BT_MKT_ADX": 0.001, "BT_MKT_SIDE": "SHORT"}),
        ("A3+B1", {"BT_BE_AT_R": 0.75, "TARGET_R_MULTS": [1.0, 2.5, 4.0],
                   "BT_MKT_FILTER": True, "BT_MKT_ADX": 0.001}),
        ("1h-base", dict(_ONE_HOUR)),
        ("1h-C1-wide2.5", dict(_ONE_HOUR, BT_WIDE_CANDLE_ATR=2.5)),
        ("1h-C2-mem7", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True)),
        ("1h-C3-onebreak", dict(_ONE_HOUR, ONE_BREAK_PER_COIL=True, FIRST_BREAK_FULL_MEMORY=True)),
        ("1h-C2+C3", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, ONE_BREAK_PER_COIL=True,
                          FIRST_BREAK_FULL_MEMORY=True)),
        ("1h-C-all", dict(_ONE_HOUR, BT_WIDE_CANDLE_ATR=2.5, COIL_MEMORY_BARS=7,
                          ONE_BREAK_PER_COIL=True, FIRST_BREAK_FULL_MEMORY=True)),
        ("1h-C-all+A3", dict(_ONE_HOUR, BT_WIDE_CANDLE_ATR=2.5, COIL_MEMORY_BARS=7,
                             ONE_BREAK_PER_COIL=True, FIRST_BREAK_FULL_MEMORY=True,
                             BT_BE_AT_R=0.75, TARGET_R_MULTS=[1.0, 2.5, 4.0])),
    ],
    # 17-Nov: FORTIS 16-Nov - gap open beyond a previous-session coil.
    # reject = live rule; first = judge the closed 09:15 candle (signal 09:20);
    # wait1 = skip the 09:15 candle, signal from 09:25 if still beyond the range.
    "gap": [
        ("15m-reject", {"SIGNAL_START_TIME": "09:15", "GAP_MODE": "reject"}),
        ("15m-first", {"SIGNAL_START_TIME": "09:15", "GAP_MODE": "first"}),
        ("15m-wait1", {"SIGNAL_START_TIME": "09:15", "GAP_MODE": "wait1"}),
        ("1h-reject", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                           GAP_MODE="reject")),
        ("1h-first", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          GAP_MODE="first")),
        ("1h-wait1", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          GAP_MODE="wait1")),
    ],
    # 17-Nov: is the RSI exhaustion cap (no LONG > 75, no SHORT < 25) worth it?
    "rsi": [
        ("15m-live", {"SIGNAL_START_TIME": "09:15"}),
        ("15m-no-rsi-cap", {"SIGNAL_START_TIME": "09:15", "RSI_EXHAUSTION_FILTER": False}),
        ("1h-live", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True)),
        ("1h-no-rsi-cap", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                               RSI_EXHAUSTION_FILTER=False)),
    ],
    # 22-Nov (user idea): add VWAP and EMA20/50 crossover to both tracks.
    # EMA on the squeeze timeframe (15m track: 15m bars; One Hour: 1h bars).
    "vwapema": [
        ("15m-live", {"SIGNAL_START_TIME": "09:15"}),
        ("15m-vwap", {"SIGNAL_START_TIME": "09:15", "BT_VWAP": True}),
        ("15m-ema", {"SIGNAL_START_TIME": "09:15", "BT_EMA_CROSS": True}),
        ("15m-vwap-ema", {"SIGNAL_START_TIME": "09:15", "BT_VWAP": True, "BT_EMA_CROSS": True}),
        ("1h-live", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False)),
        ("1h-vwap", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False, BT_VWAP=True)),
        ("1h-ema", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                        RSI_EXHAUSTION_FILTER=False, BT_EMA_CROSS=True)),
        ("1h-vwap-ema", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                             RSI_EXHAUSTION_FILTER=False, BT_VWAP=True, BT_EMA_CROSS=True)),
    ],
    # 25-Nov (INDHOTEL entry at the first red candle after RSI cooled).
    # All variants use the live same-day exit (no T1 by 15:20 -> close).
    "entryfix": [
        ("15m-live-old", {"SIGNAL_START_TIME": "09:15"}),
        ("15m-live", {"SIGNAL_START_TIME": "09:15", "BT_EXIT_SAMEDAY_NO_T1": True}),
        ("15m-candle", {"SIGNAL_START_TIME": "09:15", "BT_EXIT_SAMEDAY_NO_T1": True,
                        "BT_ENTRY_CANDLE_DIR": True}),
        ("15m-stretch", {"SIGNAL_START_TIME": "09:15", "BT_EXIT_SAMEDAY_NO_T1": True,
                         "BT_STRETCH_USED": True}),
        ("15m-both", {"SIGNAL_START_TIME": "09:15", "BT_EXIT_SAMEDAY_NO_T1": True,
                      "BT_ENTRY_CANDLE_DIR": True, "BT_STRETCH_USED": True}),
        ("1h-live-old", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                             RSI_EXHAUSTION_FILTER=False)),
        ("1h-live", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False, BT_EXIT_SAMEDAY_NO_T1=True)),
        ("1h-candle", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                           RSI_EXHAUSTION_FILTER=False, BT_EXIT_SAMEDAY_NO_T1=True,
                           BT_ENTRY_CANDLE_DIR=True)),
        ("1h-stretch", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                            RSI_EXHAUSTION_FILTER=False, BT_EXIT_SAMEDAY_NO_T1=True,
                            BT_STRETCH_USED=True)),
        ("1h-both", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False, BT_EXIT_SAMEDAY_NO_T1=True,
                         BT_ENTRY_CANDLE_DIR=True, BT_STRETCH_USED=True)),
    ],
    # 29-Nov (user): higher-timeframe confirmation (old carry rules, no same-day exit).
    "htf": [
        ("15m-base", {"SIGNAL_START_TIME": "09:15"}),
        ("15m-1h-ema20", {"SIGNAL_START_TIME": "09:15", "BT_HTF_TF": "60m", "BT_HTF_MODE": "ema20"}),
        ("15m-1h-ema2050", {"SIGNAL_START_TIME": "09:15", "BT_HTF_TF": "60m", "BT_HTF_MODE": "ema2050"}),
        ("15m-1h-st", {"SIGNAL_START_TIME": "09:15", "BT_HTF_TF": "60m", "BT_HTF_MODE": "st"}),
        ("1h-base", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False)),
        ("1h-1d-ema20", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                             RSI_EXHAUSTION_FILTER=False, BT_HTF_TF="1d", BT_HTF_MODE="ema20")),
        ("1h-1d-ema2050", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                               RSI_EXHAUSTION_FILTER=False, BT_HTF_TF="1d", BT_HTF_MODE="ema2050")),
        ("1h-1d-st", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          RSI_EXHAUSTION_FILTER=False, BT_HTF_TF="1d", BT_HTF_MODE="st")),
    ],
    # 29-Nov (user): 200 EMA filter (old carry rules, no same-day exit).
    "ema200": [
        ("15m-base", {"SIGNAL_START_TIME": "09:15"}),
        ("15m-e200-15m", {"SIGNAL_START_TIME": "09:15", "BT_EMA200_TF": "15m"}),
        ("15m-e200-1h", {"SIGNAL_START_TIME": "09:15", "BT_EMA200_TF": "60m"}),
        ("15m-e200-1d", {"SIGNAL_START_TIME": "09:15", "BT_EMA200_TF": "1d"}),
        ("1h-base", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False)),
        ("1h-e200-1h", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                            RSI_EXHAUSTION_FILTER=False, BT_EMA200_TF="60m")),
        ("1h-e200-1d", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                            RSI_EXHAUSTION_FILTER=False, BT_EMA200_TF="1d")),
    ],
    # 29-Nov (user): quant momentum ideas, one at a time (old carry rules).
    "quantmom": [
        ("15m-base", {"SIGNAL_START_TIME": "09:15"}),
        ("15m-rs20", {"SIGNAL_START_TIME": "09:15", "BT_RS_DAYS": 20}),
        ("15m-tsmom60", {"SIGNAL_START_TIME": "09:15", "BT_TSMOM_DAYS": 60}),
        ("15m-thrust", {"SIGNAL_START_TIME": "09:15", "BT_THRUST": True}),
        ("15m-vix25", {"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0}),
        # Best single filters so far (29 Nov): 200 EMA on 15m, 1h Supertrend; and together.
        ("15m-e200", {"SIGNAL_START_TIME": "09:15", "BT_EMA200_TF": "15m"}),
        ("15m-e200+1hst", {"SIGNAL_START_TIME": "09:15", "BT_EMA200_TF": "15m",
                           "BT_HTF_TF": "60m", "BT_HTF_MODE": "st"}),
        ("15m-e200+rs20", {"SIGNAL_START_TIME": "09:15", "BT_EMA200_TF": "15m", "BT_RS_DAYS": 20}),
        ("1h-base", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False)),
        ("1h-rs20", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False, BT_RS_DAYS=20)),
        ("1h-tsmom60", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                            RSI_EXHAUSTION_FILTER=False, BT_TSMOM_DAYS=60)),
        ("1h-thrust", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                           RSI_EXHAUSTION_FILTER=False, BT_THRUST=True)),
        ("1h-vix25", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0)),
    ],
    # 7 Dec (user): box detector (watch-only today) and a daily-squeeze track
    # (friend's scanner: daily coil, intraday breakout), on the LIVE settings.
    "boxdaily": [
        ("15m-live", dict(_LIVE15)),
        ("1h-live", dict(_LIVE1H)),
        ("box-live", dict(_LIVE15, SQUEEZE_DETECTOR="box", BOX_MAX_WIDTH_ATR=2.5)),
        ("either-live", dict(_LIVE15, SQUEEZE_DETECTOR="either", BOX_MAX_WIDTH_ATR=2.5)),
        ("box-long", dict(_LIVE15, SQUEEZE_DETECTOR="box", BOX_MAX_WIDTH_ATR=2.5, BT_ONLY_SIDE="LONG")),
        ("box-to1015", dict(_LIVE15, SQUEEZE_DETECTOR="box", BOX_MAX_WIDTH_ATR=2.5, SIGNAL_END_TIME="10:15")),
        ("d1-live", dict(_DAILY)),
        ("d1-norsi", dict(_DAILY, RSI_EXHAUSTION_FILTER=False)),
        ("d1-norsi-novol", dict(_DAILY, RSI_EXHAUSTION_FILTER=False, HARD_FAIL_FACTORS=["direction", "squeeze", "adx"])),
        ("d1-norsi-novol-noadx", dict(_DAILY, RSI_EXHAUSTION_FILTER=False, HARD_FAIL_FACTORS=["direction", "squeeze"])),
        ("d1-norsi-novol-nogap", dict(_DAILY, RSI_EXHAUSTION_FILTER=False, HARD_FAIL_FACTORS=["direction", "squeeze", "adx"],
                                      GAP_FILTER=False)),
        ("d1-norsi-novol-hold", dict(_DAILY, RSI_EXHAUSTION_FILTER=False, HARD_FAIL_FACTORS=["direction", "squeeze", "adx"],
                                     BT_EXIT_SAMEDAY_NO_T1=False)),
    ],
    # 8 Dec (user, COFORGE 7 Dec): One Hour squeeze of 4 candles instead of 6,
    # with and without the gap rule, on the live One Hour settings.
    "onehourmin": [
        ("1h-live", dict(_LIVE1H)),
        ("1h-min5", dict(_LIVE1H, MIN_SQUEEZE_BARS=5)),
        ("1h-min4", dict(_LIVE1H, MIN_SQUEEZE_BARS=4)),
        ("1h-nogap", dict(_LIVE1H, GAP_FILTER=False)),
        ("1h-min4-nogap", dict(_LIVE1H, MIN_SQUEEZE_BARS=4, GAP_FILTER=False)),
    ],
    # 12 Dec (user): stock-selection ideas on the live settings - NIFTY direction,
    # sector trend as a hard gate, fewer / better signals per day.
    "selection": [
        ("15m-live", dict(_LIVE15)),
        ("15m-nifty-ema15", dict(_LIVE15, BT_MKT_MODE="trend")),
        ("15m-nifty-st1h", dict(_LIVE15, BT_MKT_MODE="st1h")),
        ("15m-nifty-ema20d", dict(_LIVE15, BT_MKT_MODE="ema20d")),
        ("15m-sector-against", dict(_LIVE15, BT_SECTOR_GATE="against")),
        ("15m-sector-aligned", dict(_LIVE15, BT_SECTOR_GATE="aligned")),
        ("15m-top2", dict(_LIVE15, MAX_SIGNALS_PER_DAY=2)),
        ("15m-top3", dict(_LIVE15, MAX_SIGNALS_PER_DAY=3)),
        ("15m-score85", dict(_LIVE15, EQ_MIN_COMPOSITE=0.85, MIN_COMPOSITE=0.80)),
        ("1h-live", dict(_LIVE1H)),
        ("1h-nifty-ema15", dict(_LIVE1H, BT_MKT_MODE="trend")),
        ("1h-nifty-st1h", dict(_LIVE1H, BT_MKT_MODE="st1h")),
        ("1h-nifty-ema20d", dict(_LIVE1H, BT_MKT_MODE="ema20d")),
        ("1h-sector-against", dict(_LIVE1H, BT_SECTOR_GATE="against")),
        ("1h-sector-aligned", dict(_LIVE1H, BT_SECTOR_GATE="aligned")),
        ("1h-top2", dict(_LIVE1H, MAX_SIGNALS_PER_DAY=2)),
        ("1h-top3", dict(_LIVE1H, MAX_SIGNALS_PER_DAY=3)),
        ("1h-score80", dict(_LIVE1H, EQ_MIN_COMPOSITE=0.80, MIN_COMPOSITE=0.75)),
    ],
    # 13 Dec (user): confirm the two selection changes - 15m score threshold at
    # 0.80 / 0.85 / 0.90 (index threshold 0.05 lower, as in "selection") and the
    # One Hour sector-against gate, alone and together; COMBOS below = both tracks.
    "selcombo": [
        ("15m-live", dict(_LIVE15)),
        ("15m-sc80", dict(_LIVE15, EQ_MIN_COMPOSITE=0.80, MIN_COMPOSITE=0.75)),
        ("15m-sc85", dict(_LIVE15, EQ_MIN_COMPOSITE=0.85, MIN_COMPOSITE=0.80)),
        ("15m-sc90", dict(_LIVE15, EQ_MIN_COMPOSITE=0.90, MIN_COMPOSITE=0.85)),
        ("15m-sc85-sector", dict(_LIVE15, EQ_MIN_COMPOSITE=0.85, MIN_COMPOSITE=0.80,
                                 BT_SECTOR_GATE="against")),
        ("1h-live", dict(_LIVE1H)),
        ("1h-sector", dict(_LIVE1H, BT_SECTOR_GATE="against")),
        ("1h-sector-st1h", dict(_LIVE1H, BT_SECTOR_GATE="against", BT_MKT_MODE="st1h")),
        ("1h-sector-sc80", dict(_LIVE1H, BT_SECTOR_GATE="against", EQ_MIN_COMPOSITE=0.80,
                                MIN_COMPOSITE=0.75)),
    ],
    # 13 Dec review of the live ledger (30 Oct-11 Dec): one new switch at a time
    # on top of the live rules, each with its own baseline row. Not here:
    # OI_SCORE_NEUTRAL - the backtest already scores OI as 0.5; that switch is
    # for LIVE, to make it take the trades this backtest tests. Note: with OI at
    # 0.5 the only stock scores above 0.75 are 0.7875 and 0.9125, so EQ score
    # thresholds 0.80, 0.85 and 0.90 select the same trades here.
    "dec13": [
        ("15m-live", dict(_LIVE15)),
        ("15m-g1-slotvol", dict(_LIVE15, VOLUME_BASELINE_ALL_DAY=True)),
        ("15m-g2-inplay", dict(_LIVE15, IN_PLAY_FILTER=True)),
        ("15m-g3-mom-sign", dict(_LIVE15, SQZ_MOM_MODE="sign")),
        ("15m-g3-mom-rising", dict(_LIVE15, SQZ_MOM_MODE="rising")),
        ("15m-g4-coil8", dict(_LIVE15, MIN_SQUEEZE_BARS=8)),
        ("15m-g4-coil10", dict(_LIVE15, MIN_SQUEEZE_BARS=10)),
        ("15m-g4-coil12", dict(_LIVE15, MIN_SQUEEZE_BARS=12)),
        ("15m-g5-ext0.3", dict(_LIVE15, EXT_MAX_ATR=0.3)),
        ("15m-g5-ext0.5", dict(_LIVE15, EXT_MAX_ATR=0.5)),
        ("15m-g5-ext0.8", dict(_LIVE15, EXT_MAX_ATR=0.8)),
        ("15m-g5-bar2", dict(_LIVE15, EXT_MAX_BAR_ATR=2.0)),
    ],
    # Same switches on the One Hour track (gate 4 left out: longer coils did not
    # help the live 1H trades; add MIN_SQUEEZE_BARS variants here to check).
    # 17 Dec (user): One Hour only, volume 3x stocks / 2.5x index (live 2x / VOLUME_MULT).
    # 19 Dec (user): breakouts missed like WAAREEENER 17-18 Dec (weak break,
    # coil memory ran out overnight, real move at the next open). Base = live
    # One Hour incl. the sector gate (live from 18 Dec).
    # 19 Dec (user): live sweeps mostly come from the 09:15 candle / overnight
    # window. Base = live One Hour with sector gate. Composite without a sweep is
    # 0.7125 (OI neutral), so a lost sweep usually means no trade.
    "sweep1h": [
        ("1h-live", dict(_LIVE1H, BT_SECTOR_GATE="against")),
        ("1h-sweep-session", dict(_LIVE1H, BT_SECTOR_GATE="against", SWEEP_SESSION_ONLY=True)),
        ("1h-sweep-noopen", dict(_LIVE1H, BT_SECTOR_GATE="against", SWEEP_SKIP_OPEN=True)),
        ("1h-sweep-both", dict(_LIVE1H, BT_SECTOR_GATE="against", SWEEP_SESSION_ONLY=True, SWEEP_SKIP_OPEN=True)),
        ("1h-sweep-off", dict(_LIVE1H, BT_SECTOR_GATE="against", FACTOR_WEIGHTS=dict(
            direction=0.18, squeeze=0.17, volume=0.15, adx=0.10, rsi=0.10, structure=0.10, sweep=0.0,
            oi=0.07, htf=0.05))),
    ],
    "missed1h": [
        ("1h-live", dict(_LIVE1H, BT_SECTOR_GATE="against")),
        ("1h-mem14", dict(_LIVE1H, BT_SECTOR_GATE="against", COIL_MEMORY_BARS=14)),
        ("1h-rearm", dict(_LIVE1H, BT_SECTOR_GATE="against", SESSION_REARM=True)),
        ("1h-mem14-rearm", dict(_LIVE1H, BT_SECTOR_GATE="against", COIL_MEMORY_BARS=14, SESSION_REARM=True)),
        ("1h-mem21-rearm", dict(_LIVE1H, BT_SECTOR_GATE="against", COIL_MEMORY_BARS=21, SESSION_REARM=True)),
    ],
    "vol1h": [
        ("1h-live", dict(_LIVE1H)),
        ("1h-vol3", dict(_LIVE1H, EQ_VOLUME_MULT=3.0, VOLUME_MULT=2.5)),
        ("1h-vol2.5", dict(_LIVE1H, EQ_VOLUME_MULT=2.5, VOLUME_MULT=2.5)),
        ("1h-vol3-sector", dict(_LIVE1H, EQ_VOLUME_MULT=3.0, VOLUME_MULT=2.5, BT_SECTOR_GATE="against")),
        ("1h-sector", dict(_LIVE1H, BT_SECTOR_GATE="against")),
    ],
    "dec13-1h": [
        ("1h-live", dict(_LIVE1H)),
        ("1h-g1-slotvol", dict(_LIVE1H, VOLUME_BASELINE_ALL_DAY=True)),
        ("1h-g2-inplay", dict(_LIVE1H, IN_PLAY_FILTER=True)),
        ("1h-g3-mom-sign", dict(_LIVE1H, SQZ_MOM_MODE="sign")),
        ("1h-g3-mom-rising", dict(_LIVE1H, SQZ_MOM_MODE="rising")),
        ("1h-g5-ext0.3", dict(_LIVE1H, EXT_MAX_ATR=0.3)),
        ("1h-g5-ext0.5", dict(_LIVE1H, EXT_MAX_ATR=0.5)),
        ("1h-g5-ext0.8", dict(_LIVE1H, EXT_MAX_ATR=0.8)),
        ("1h-g5-bar2", dict(_LIVE1H, EXT_MAX_BAR_ATR=2.0)),
    ],
    # 3 Dec: replay the live period to compare with live paper trades (live_vs_bt.py).
    # 26 Dec (user): why did the backtest skip TRENT 23 Dec 09:30? BT_TRACE.
    "trent1h": [
        ("1h-live", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True, RSI_EXHAUSTION_FILTER=False,
                         BT_EXIT_SAMEDAY_NO_T1=True, BT_VIX_PCT_MIN=25.0, BT_SECTOR_GATE="against")),
    ],
    "livecheck": [
        ("15m-live", {"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60,
                      "BT_EXIT_SAMEDAY_NO_T1": True}),
        ("15m-old", {"SIGNAL_START_TIME": "09:15", "BT_EXIT_SAMEDAY_NO_T1": True}),
        ("1h-live", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True, RSI_EXHAUSTION_FILTER=False, BT_EXIT_SAMEDAY_NO_T1=True, BT_VIX_PCT_MIN=25.0)),
        ("1h-old", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True, RSI_EXHAUSTION_FILTER=False, BT_EXIT_SAMEDAY_NO_T1=True)),
    ],
    # 2 Dec rerun: stop width only (cache key fixed).
    "slwidth": [
        ("15m-live", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True})),
        ("15m-sl1.0", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, POS_SL_ATR_MULT=1.0)),
        ("15m-sl2.0", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, POS_SL_ATR_MULT=2.0)),
        ("15m-sl2.5", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, POS_SL_ATR_MULT=2.5)),
        ("1h-live", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True, RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True)),
        ("1h-sl1.0", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True, RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True, POS_SL_ATR_MULT=1.0)),
        ("1h-sl2.0", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True, RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True, POS_SL_ATR_MULT=2.0)),
        ("1h-sl2.5", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True, RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True, POS_SL_ATR_MULT=2.5)),
    ],
    # 2 Dec (user): stop-loss width, first-signal time and gap opens, on the LIVE
    # settings (15m VIX25 + 60-day trend, One Hour VIX25, same-day close if no T1).
    "slstart": [
        ("15m-live", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True})),
        ("15m-from0930", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, BT_MIN_SIGNAL_TIME="09:30")),
        ("15m-from0945", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, BT_MIN_SIGNAL_TIME="09:45")),
        ("15m-from1000", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, BT_MIN_SIGNAL_TIME="10:00")),
        ("15m-gap-wait1", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, GAP_MODE="wait1")),
        ("15m-gap-first", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, GAP_MODE="first")),
        ("15m-sl1.0", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, POS_SL_ATR_MULT=1.0)),
        ("15m-sl2.0", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, POS_SL_ATR_MULT=2.0)),
        ("15m-sl2.5", dict({"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0, "BT_TSMOM_DAYS": 60, "BT_EXIT_SAMEDAY_NO_T1": True}, POS_SL_ATR_MULT=2.5)),
        ("1h-live", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True)),
        ("1h-from0945", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                             RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True,
                             BT_MIN_SIGNAL_TIME="09:45")),
        ("1h-from1015", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                             RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True,
                             BT_MIN_SIGNAL_TIME="10:15")),
        ("1h-gap-wait1", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                              RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True,
                              GAP_MODE="wait1")),
        ("1h-gap-first", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                              RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True,
                              GAP_MODE="first")),
        ("1h-sl1.0", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True,
                          POS_SL_ATR_MULT=1.0)),
        ("1h-sl2.0", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True,
                          POS_SL_ATR_MULT=2.0)),
        ("1h-sl2.5", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_EXIT_SAMEDAY_NO_T1=True,
                          POS_SL_ATR_MULT=2.5)),
    ],
    # 29 Nov: combine the VIX filter with the best other filters + cut-off sensitivity.
    "vixcombo": [
        ("15m-base", {"SIGNAL_START_TIME": "09:15"}),
        ("15m-vix20", {"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 20.0}),
        ("15m-vix25", {"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0}),
        ("15m-vix30", {"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 30.0}),
        ("15m-vix25+e200", {"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0,
                            "BT_EMA200_TF": "15m"}),
        ("15m-vix25+tsmom60", {"SIGNAL_START_TIME": "09:15", "BT_VIX_PCT_MIN": 25.0,
                               "BT_TSMOM_DAYS": 60}),
        ("1h-base", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                         RSI_EXHAUSTION_FILTER=False)),
        ("1h-vix20", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=20.0)),
        ("1h-vix25", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0)),
        ("1h-vix30", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                          RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=30.0)),
        ("1h-vix25+thrust", dict(_ONE_HOUR, COIL_MEMORY_BARS=7, FIRST_BREAK_FULL_MEMORY=True,
                                 RSI_EXHAUSTION_FILTER=False, BT_VIX_PCT_MIN=25.0, BT_THRUST=True)),
    ],
    "sqztf": [
        ("15m-live", {}),
        ("15m-pure", {"BT_NO_TIME_RULES": True}),
        ("1h-pure-st15m", {"BT_NO_TIME_RULES": True, "BT_SQZ_TF": "60m",
                           "REQUIRE_INTRADAY_SQUEEZE": False}),
        ("1h-pure-st1h", {"BT_NO_TIME_RULES": True, "BT_SQZ_TF": "60m", "BT_ST_TF": "sqz",
                          "REQUIRE_INTRADAY_SQUEEZE": False}),
        ("1d-pure-st15m", {"BT_NO_TIME_RULES": True, "BT_SQZ_TF": "1d",
                           "REQUIRE_INTRADAY_SQUEEZE": False}),
        ("1d-pure-st1d", {"BT_NO_TIME_RULES": True, "BT_SQZ_TF": "1d", "BT_ST_TF": "sqz",
                          "REQUIRE_INTRADAY_SQUEEZE": False}),
    ],
    # 1-Nov rules: first-break range + coil memory, ADX 18 (stocks and indices).
    "nov1": [
        ("old-live", {"BREAKOUT_MODE": "legacy", "EQ_ADX_THRESHOLD": 22.0, "ADX_THRESHOLD": 20.0}),
        ("first-break-only", {"BREAKOUT_MODE": "first_break", "EQ_ADX_THRESHOLD": 22.0,
                              "ADX_THRESHOLD": 20.0}),
        ("adx18-only", {"BREAKOUT_MODE": "legacy", "EQ_ADX_THRESHOLD": 18.0, "ADX_THRESHOLD": 18.0}),
        ("new-rules", {"BREAKOUT_MODE": "first_break", "EQ_ADX_THRESHOLD": 18.0,
                       "ADX_THRESHOLD": 18.0}),
    ],
    # 27-Oct review: trend day (+) vs range day (-). Market-context gates,
    # Supertrend agreement at entry, same-direction clustering, late entries.
    # Risk controls: VIX regime, loss limits, sector cap (plus walk-forward).
    "risk": [
        ("live-rules", {}),
        ("vix-skip-top-25pct", {"BT_VIX_PCT_MAX": 75.0}),
        ("vix-skip-bottom-25pct", {"BT_VIX_PCT_MIN": 25.0}),
        ("vix-middle-only", {"BT_VIX_PCT_MIN": 25.0, "BT_VIX_PCT_MAX": 75.0}),
        ("loss-limits-2R-day-5R-week", {"BT_DAY_LOSS_R": 2.0, "BT_WEEK_LOSS_R": 5.0}),
        ("sector-cap-2", {"BT_SECTOR_MAX": 2}),
        ("all-risk", {"BT_DAY_LOSS_R": 2.0, "BT_WEEK_LOSS_R": 5.0, "BT_SECTOR_MAX": 2}),
    ],
    "regime": [
        ("live-rules", {}),
        ("nifty-trend-adx20", {"BT_MKT_FILTER": True, "BT_MKT_ADX": 20.0}),
        ("nifty-vs-day-open", {"BT_DAY_FILTER": True}),
        ("supertrend-agrees", {"BT_ST_ALIGN": True}),
        ("cluster-max2-30min", {"BT_CLUSTER_MAX": 2, "BT_CLUSTER_MINUTES": 30}),
        ("no-entry-after-1430", {"SIGNAL_END_TIME": "14:30"}),
        ("combo-trend+st+cluster", {"BT_MKT_FILTER": True, "BT_MKT_ADX": 20.0, "BT_ST_ALIGN": True,
                                    "BT_CLUSTER_MAX": 2, "BT_CLUSTER_MINUTES": 30}),
        ("combo-day+st+cluster", {"BT_DAY_FILTER": True, "BT_ST_ALIGN": True,
                                  "BT_CLUSTER_MAX": 2, "BT_CLUSTER_MINUTES": 30}),
    ],
    # 26-Oct ATHERENERG: a flat afternoon coil after a trending morning that
    # Bollinger-inside-Keltner never registered. Does a tight-range box setup
    # add winners, or just more signals?
    "box": [
        ("live-rules", {}),
        ("either-1.5", {"SQUEEZE_DETECTOR": "either", "BOX_MAX_WIDTH_ATR": 1.5}),
        ("either-2.0", {"SQUEEZE_DETECTOR": "either", "BOX_MAX_WIDTH_ATR": 2.0}),
        ("either-2.5", {"SQUEEZE_DETECTOR": "either", "BOX_MAX_WIDTH_ATR": 2.5}),
        ("live-no-rsi-cap", {"RSI_EXHAUSTION_FILTER": False}),
        ("either-2.0-no-rsi-cap", {"SQUEEZE_DETECTOR": "either", "BOX_MAX_WIDTH_ATR": 2.0,
                                   "RSI_EXHAUSTION_FILTER": False}),
    ],
    "oct25": [
        ("live-rules", {}),
        ("eod-exit", {"BT_EXIT_EOD": True}),
        ("targets-1R-2R-3R", {"TARGET_R_MULTS": [1.0, 2.0, 3.0]}),
        ("start-0945", {"SIGNAL_START_TIME": "09:45"}),
        ("stock-volume-3x", {"EQ_VOLUME_MULT": 3.0}),
        ("trail-after-tp1", {"BT_TRAIL_AFTER_TP1": True}),
        ("combo-eod+1R+0945+trailTP1", {"BT_EXIT_EOD": True, "TARGET_R_MULTS": [1.0, 2.0, 3.0],
                                         "SIGNAL_START_TIME": "09:45", "BT_TRAIL_AFTER_TP1": True}),
    ],
}


def _set_cfg(cfg, changes: Dict) -> Dict:
    """Apply attribute changes; returns the previous values for restoring."""
    saved = {}
    for k, v in changes.items():
        saved[k] = getattr(cfg, k, None)
        setattr(cfg, k, v)
    return saved


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Backtest the live squeeze strategy")
    ap.add_argument("--days", type=int, default=180, help="5-minute history to replay")
    ap.add_argument("--symbols", type=str, default="")
    ap.add_argument("--label", type=str, default="live-rules")
    ap.add_argument("--set", action="append", default=[], help="KEY=VALUE config override")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--preset", type=str, default="base", help="variant set, e.g. oct25")
    args = ap.parse_args(argv)

    overrides = _apply_overrides(args.set)
    from backfill_history import start_health_server
    start_health_server()          # Railway's shared /health check
    from config import cfg
    from candle_store import CandleStore
    from database import engine
    from filters import FilterEngine

    if cfg.SQUEEZE_TIMEFRAME != "15m":
        logger.warning("SQUEEZE_TIMEFRAME=%s - this backtest models the 15m hybrid mode",
                       cfg.SQUEEZE_TIMEFRAME)
    filters = FilterEngine(cfg)
    global MARKET
    try:
        nifty = load_series(engine, "NIFTY 50", "5m", args.days)
        if len(nifty) > 100:
            MARKET = MarketState(nifty, CandleStore.__new__(CandleStore))
            logger.info("Market context: NIFTY 50, %d bars", len(nifty))
            try:
                from sqlalchemy import text as _t
                with engine.connect() as _c:
                    _d1 = pd.read_sql(_t("SELECT timestamp, close FROM hist_candles WHERE symbol = 'NIFTY 50' "
                                         "AND timeframe = '1d' ORDER BY timestamp"), _c)
                if len(_d1) > 30:
                    MARKET.set_daily(_d1)
                    logger.info("Market context: NIFTY daily, %d closes", len(_d1))
            except Exception as exc:
                logger.warning("NIFTY daily unavailable: %s", exc)
    except Exception as exc:
        logger.warning("Market context unavailable: %s", exc)
    global SECTOR_IDX
    try:
        import sector_trend as _st
        import sectors as _sec
        from sqlalchemy import text as _t2
        with engine.connect() as _c:
            have = {r[0] for r in _c.execute(_t2(
                "SELECT DISTINCT symbol FROM hist_candles WHERE timeframe = '15m' AND symbol LIKE 'NIFTY %'"))}
        industries = _sec.load()
        sym_idx = {}
        for sym, ind in industries.items():
            if sym.upper() in _st.BANKS:
                cands = ["NIFTY BANK"]
            else:
                cands = _st.INDUSTRY_INDEX.get((ind or "").strip().lower()) or []
            for c_ in cands:
                if c_ in have:
                    sym_idx[sym.upper()] = c_
                    break
        for b in _st.BANKS:
            if "NIFTY BANK" in have:
                sym_idx[b] = "NIFTY BANK"
        names = sorted(set(sym_idx.values()))
        frames = {}
        with engine.connect() as _c:
            for n_ in names:
                frames[n_] = pd.read_sql(_t2("SELECT timestamp, open, high, low, close FROM hist_candles "
                                             "WHERE symbol = :s AND timeframe = '15m' ORDER BY timestamp"),
                                         _c, params={"s": n_})
        if frames:
            SECTOR_IDX = SectorIndexState(frames, sym_idx)
            logger.info("Sector indices: %d (%s), %d stocks mapped", len(frames), ", ".join(names), len(sym_idx))
    except Exception as exc:
        logger.warning("Sector indices unavailable: %s", exc)
    global VIX, SECTOR_MAP
    try:
        from sqlalchemy import text as _text
        with engine.connect() as conn:
            vix = pd.read_sql(_text("SELECT timestamp, close FROM hist_candles WHERE symbol = 'INDIA VIX' "
                                    "AND timeframe = '1d' ORDER BY timestamp"), conn)
        if len(vix) > 60:
            VIX = VixState(vix)
            logger.info("VIX context: %d daily closes", len(vix))
    except Exception as exc:
        logger.warning("VIX context unavailable: %s", exc)
    try:
        import sectors
        SECTOR_MAP = dict(sectors.load())
        logger.info("Sector map: %d symbols", len(SECTOR_MAP))
    except Exception as exc:
        logger.warning("Sector map unavailable: %s", exc)
    store = CandleStore.__new__(CandleStore)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()] or list_symbols(engine)
    logger.info("Backtest '%s': %d symbols, %d days | mode=%s squeeze=%s ADX eq>%s idx>%s "
                "| overrides=%s", args.label, len(symbols), args.days, cfg.TRADING_MODE,
                cfg.SQUEEZE_TIMEFRAME, cfg.EQ_ADX_THRESHOLD, cfg.ADX_THRESHOLD, overrides)

    variants = PRESETS.get(args.preset, PRESETS["base"])
    if args.preset != "base":
        logger.info("Preset '%s': %s", args.preset, ", ".join(v[0] for v in variants))

    t0 = _time.time()
    per_variant: Dict[str, List[Dict]] = {v[0]: [] for v in variants}
    rejects: Dict[str, int] = {}
    rejects_by: Dict[str, Dict[str, int]] = {v[0]: {} for v in variants}
    for n, sym in enumerate(symbols, 1):
        try:
            d5 = load_series(engine, sym, "5m", args.days)
            if len(d5) < 400:
                continue
            cache: Dict = {}
            q15 = store.resample(d5, "15m")
            tf_bars = {"15m": q15}
            for name, changes in variants:
                saved = _set_cfg(cfg, changes)
                try:
                    bt = SymbolBacktest(sym, d5, cfg, filters, store, cache, q15, tf_bars)
                    per_variant[name] += bt.run()
                    for k, v in bt.rejects.items():
                        rejects_by[name][k] = rejects_by[name].get(k, 0) + v
                    if name == variants[0][0]:
                        for k, v in bt.rejects.items():
                            rejects[k] = rejects.get(k, 0) + v
                finally:
                    _set_cfg(cfg, saved)
        except Exception as exc:
            logger.warning("%s failed: %s", sym, exc)
        if n % 20 == 0 or n == len(symbols):
            logger.info("Progress %d/%d | %s | %.1f min", n, len(symbols),
                        {k: len(v) for k, v in per_variant.items()}, (_time.time() - t0) / 60)

    if len(variants) > 1:
        comparison = {}
        capped_by: Dict[str, List[Dict]] = {}
        for name, changes in variants:
            saved = _set_cfg(cfg, changes)
            try:
                capped = apply_portfolio_caps(per_variant[name], cfg.MAX_SIGNALS_PER_DAY,
                                              cfg.MAX_OPEN_POSITIONS)
            finally:
                _set_cfg(cfg, saved)
            capped_by[name] = capped
            r = report(capped, name, {})
            eq = [t for t in capped if t.get("asset") == "EQUITY"]
            comparison[name] = {"changes": {k: str(v) for k, v in changes.items()},
                                "all": r["overall"], "stocks_only": stats([t["r"] for t in eq]),
                                "by_half": r.get("by_half"), "by_exit": r.get("by_exit"),
                                "by_setup": r.get("by_setup"),
                                "by_direction": r.get("by_direction"),
                                "tp1_hit%": r.get("tp1_hit%"),
                                "median_hold_bars5m": r.get("median_bars_held"),
                                "uncapped": stats([t["r"] for t in per_variant[name]]),
                                "monte_carlo": monte_carlo([t["r"] for t in capped]),
                                "monte_carlo_uncapped": monte_carlo([t["r"] for t in per_variant[name]]),
                                "top_rejections": dict(sorted(rejects_by[name].items(),
                                                              key=lambda x: -x[1])[:8])}
            if not args.no_save:
                try:
                    save_trades(engine, capped, "cmp" + uuid.uuid4().hex[:6], args.preset + ":" + name)
                except Exception as exc:
                    logger.warning("Could not save %s: %s", name, exc)
        for name, val in comparison.items():
            logger.info("VARIANT %s %s", name, json.dumps(val, default=str))
        for cname, parts in COMBOS.get(args.preset, {}).items():
            merged = [t for n in parts for t in capped_by.get(n, [])]
            if not merged:
                continue
            merged.sort(key=lambda t: t["entry_time"])
            r = report(merged, cname, {})
            logger.info("COMBO %s %s", cname, json.dumps({
                "parts": parts, "all": r["overall"], "by_half": r.get("by_half"),
                "by_month": r.get("by_month"),
                "monte_carlo": monte_carlo([t["r"] for t in merged])}, default=str))
        try:
            wf = walk_forward(capped_by)
            if wf:
                logger.info("WALKFORWARD %s", json.dumps(wf, default=str))
        except Exception as exc:
            logger.warning("Walk-forward failed: %s", exc)
        logger.info("TOP REJECTIONS (base) %s",
                    json.dumps(dict(sorted(rejects.items(), key=lambda x: -x[1])[:12])))
        logger.info("BACKTEST DONE preset=%s minutes=%.1f", args.preset, (_time.time() - t0) / 60)
        return 0

    all_trades = per_variant[variants[0][0]]

    capped = apply_portfolio_caps(all_trades, cfg.MAX_SIGNALS_PER_DAY, cfg.MAX_OPEN_POSITIONS)
    notes = {"days": args.days, "symbols": len(symbols), "overrides": overrides,
             "max_signals_per_day": cfg.MAX_SIGNALS_PER_DAY,
             "max_open_positions": cfg.MAX_OPEN_POSITIONS,
             "oi": "unknown in spot history - scored neutral 0.5",
             "index_volume": "none in spot history - volume check neutral for indices",
             "expiry_exit": "not simulated", "intrabar": "stop assumed before target",
             "minutes": round((_time.time() - t0) / 60, 1),
             "top_rejections": dict(sorted(rejects.items(), key=lambda x: -x[1])[:12])}
    run_id = uuid.uuid4().hex[:8]
    rep_all = report(all_trades, args.label + " (no portfolio caps)", {})
    rep = report(capped, args.label, notes)
    rep["run_id"] = run_id
    rep["uncapped_overall"] = rep_all["overall"]
    rep["uncapped_by_asset"] = rep_all.get("by_asset")

    if not args.no_save:
        try:
            save_trades(engine, capped, run_id, args.label)
            save_trades(engine, all_trades, run_id, args.label + "-uncapped")
        except Exception as exc:
            logger.warning("Could not save trades: %s", exc)

    for key, val in rep.items():
        logger.info("RESULT %s %s", key, json.dumps(val, default=str))
    logger.info("BACKTEST DONE run_id=%s", run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
