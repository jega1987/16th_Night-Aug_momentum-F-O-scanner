"""
Signal confluence scoring.

Each factor returns a score in [0, 1]. Factors listed in cfg.HARD_FAIL_FACTORS
must score a full 1.0 or the setup is rejected; the rest feed a weighted
composite that has to clear cfg.MIN_COMPOSITE.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import pandas as pd

from indicators import (adx, atr, bars_since, breakout_states, compression_setups, ema, rsi,
                        squeeze_momentum, squeeze_range, squeeze_start_timestamp, swing_points)


@dataclass
class FilterResult:
    passed: bool = False
    direction: Optional[str] = None
    reason: str = ""
    scores: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, float] = field(default_factory=dict)


class FilterEngine:
    def __init__(self, config):
        self.cfg = config

    # ------------------------------------------------------------------ #
    def apply_all(self, df: pd.DataFrame, htf: pd.DataFrame = None,
                  oi: Optional[Dict] = None, symbol: str = None,
                  sqz_df: pd.DataFrame = None,
                  vol_baseline: Optional[float] = None,
                  in_play: Optional[Dict] = None) -> FilterResult:
        """
        `symbol` selects the index or equity threshold set. Stocks gap harder,
        trend more cleanly and reverse faster than indices, so they get their
        own volume, ADX and composite bars rather than inheriting index tuning.

        `sqz_df` switches on the hybrid mode (SQUEEZE_TIMEFRAME=15m): the
        squeeze and its high/low come from these COMPLETED higher-timeframe
        bars, while the breakout close, volume, ADX and RSI are still judged on
        the 5-minute frame `df`. Without it, everything runs on `df` as before.

        `vol_baseline`, when given, replaces the rolling volume average - used
        in the opening minutes, where the last 20 bars are yesterday's quiet
        afternoon and any opening bar would look like a surge (and all day with
        VOLUME_BASELINE_ALL_DAY).

        `in_play`, when given, is indicators.in_play_stats() for the breakout
        bar ({"rvol_day", "move_atr"}); IN_PLAY_FILTER needs it for stocks.
        """
        cfg = self.cfg
        res = FilterResult()
        vol_mult = cfg.volume_mult(symbol) if symbol else cfg.VOLUME_MULT
        adx_min = cfg.adx_threshold(symbol) if symbol else cfg.ADX_THRESHOLD
        min_composite = cfg.min_composite(symbol) if symbol else cfg.MIN_COMPOSITE
        res.meta["asset_class"] = ("INDEX" if (symbol and cfg.is_index(symbol)) else "EQUITY")

        min_bars = max(cfg.BB_LENGTH, cfg.KC_LENGTH, cfg.VOLUME_MA_LEN, cfg.ADX_LENGTH) + 10
        if df is None or len(df) < min_bars:
            res.reason = f"Not enough candles ({0 if df is None else len(df)} < {min_bars})"
            return res

        latest = df.iloc[-1]
        hybrid = sqz_df is not None
        if hybrid and len(sqz_df) < max(cfg.BB_LENGTH, cfg.KC_LENGTH) + cfg.MIN_SQUEEZE_BARS:
            res.reason = f"Not enough {cfg.SQUEEZE_TIMEFRAME} candles for the squeeze ({len(sqz_df)})"
            return res
        base = sqz_df if hybrid else df
        if (cfg.BREAKOUT_MODE == "first_break" and hybrid and "timestamp" in df.columns
                and "timestamp" in base.columns):
            early = self._first_break(df, base, res)
            if early is not None:
                early.meta.pop("_started", None)
                return early
            direction = res.direction
            hi, lo = res.meta["squeeze_high"], res.meta["squeeze_low"]
            started = res.meta.pop("_started", None)
            latest = df.iloc[-1]
            close = float(latest["close"])
        else:
            # One or more coil detectors (cfg.SQUEEZE_DETECTOR). The first one
            # whose coil is fresh - recently released, or still on and old enough
            # in hybrid mode - supplies the range; otherwise the first is reported.
            chosen = None
            for name, in_sqz, sqz_dur, fired in compression_setups(base, cfg):
                since_fire = bars_since(fired)
                # Hybrid: a coil that is still on counts once it is old enough -
                # the 5-minute close breaking its range IS the release, often a
                # bar or two before the 15-minute bands confirm it.
                live_coil = bool(hybrid and in_sqz.iloc[-1]
                                 and int(sqz_dur.iloc[-1]) >= cfg.MIN_SQUEEZE_BARS)
                cand = (name, in_sqz, sqz_dur, since_fire, live_coil)
                if chosen is None:
                    chosen = cand
                if since_fire <= cfg.MAX_BARS_SINCE_FIRE or live_coil:
                    chosen = cand
                    break
            setup, in_sqz, sqz_dur, since_fire, live_coil = chosen
            hi, lo = squeeze_range(base, in_sqz, sqz_dur, cfg.SQUEEZE_RANGE_MAX_BARS)

            res.meta.update({
                "setup": setup,
                "squeeze_tf": cfg.SQUEEZE_TIMEFRAME if hybrid else cfg.TIMEFRAME,
                "in_squeeze": bool(in_sqz.iloc[-1]),
                "squeeze_bars": int(sqz_dur.iloc[-1]),
                "bars_since_fire": int(min(since_fire, 9999)),
                "squeeze_high": round(hi, 2),
                "squeeze_low": round(lo, 2),
                "close": float(latest["close"]),
                # The breakout bar's own extremes - a structural stop reference.
                "bar_high": float(latest["high"]),
                "bar_low": float(latest["low"]),
            })
            if "timestamp" in df.columns:
                res.meta["bar_time"] = str(latest["timestamp"])

            # 1. Squeeze must have actually released recently ------------------
            fresh = since_fire <= cfg.MAX_BARS_SINCE_FIRE or live_coil
            res.scores["squeeze"] = 1.0 if fresh else 0.0
            if res.scores["squeeze"] < 1.0 and "squeeze" in cfg.HARD_FAIL_FACTORS:
                if in_sqz.iloc[-1]:
                    res.reason = (f"Still compressing ({int(sqz_dur.iloc[-1])}/{cfg.MIN_SQUEEZE_BARS} "
                                  f"{cfg.SQUEEZE_TIMEFRAME} bars)" if hybrid else "Still compressing")
                else:
                    res.reason = f"No squeeze release in last {cfg.MAX_BARS_SINCE_FIRE} bars"
                return res

            # 1b. ...and the coil has to belong to this session. A squeeze that
            # started yesterday afternoon and "released" on today's opening bar is
            # an overnight gap wearing a Bollinger band, not a compression.
            started = None
            if "timestamp" in df.columns and "timestamp" in base.columns:
                started = squeeze_start_timestamp(base, in_sqz, sqz_dur)
                if started is not None:
                    res.meta["squeeze_start"] = started.strftime("%d-%m %H:%M")
            if cfg.REQUIRE_INTRADAY_SQUEEZE and "timestamp" in df.columns:
                last_ts = pd.Timestamp(latest["timestamp"])
                if started is not None:
                    if started.date() != last_ts.date():
                        res.scores["squeeze"] = 0.0
                        res.reason = f"Squeeze spans the previous session (began {started:%d-%m %H:%M})"
                        return res

            # 2. Direction: close outside the compression range ----------------
            close = float(latest["close"])
            if close > hi:
                res.direction = "LONG"
                res.scores["direction"] = 1.0
            elif close < lo:
                res.direction = "SHORT"
                res.scores["direction"] = 1.0
            else:
                res.scores["direction"] = 0.0
                res.reason = f"Close {close:.2f} inside squeeze range {lo:.2f}-{hi:.2f}"
                return res
            direction = res.direction

        # 2b. Gap filter. When the coil began on an earlier day, today's open
        # may already sit beyond the range - the "breakout" happened overnight
        # and this bar is just confirming a gap (the TECHM 16-Oct case).
        if cfg.GAP_FILTER and started is not None and "timestamp" in df.columns:
            gap_reason = self._gap_reason(df, base, direction, hi, lo, started)
            if gap_reason:
                res.scores["gap"] = 0.0
                res.reason = gap_reason
                return res

        # 2c. 13 Dec 2026 review measures: extension beyond the range, candle
        # size, squeeze momentum, in-play numbers. Recorded in meta; they only
        # block, at the verdict, when their switch is on (_review_gates).
        review = self._review_measures(df, base, htf, direction, close, hi, lo, in_play, res)

        # 3. Volume expansion (MA excludes the breakout bar itself) --------
        vol_len = cfg.VOLUME_MA_LEN
        vol_hist = df["volume"].iloc[-(vol_len + 1):-1]
        vol_avg = float(vol_hist.mean()) if len(vol_hist) else 0.0
        if vol_baseline and vol_baseline > 0:
            vol_avg = float(vol_baseline)
            res.meta["vol_basis"] = "same-slot"
        cur_vol = float(latest["volume"])
        if vol_avg <= 0:
            # Cash indices publish no volume. Don't fake a pass - score neutral
            # and let the composite decide.
            res.scores["volume"] = 0.0 if "volume" not in cfg.HARD_FAIL_FACTORS else 1.0
            vol_ratio = 0.0
        else:
            vol_ratio = cur_vol / vol_avg
            res.scores["volume"] = 1.0 if vol_ratio >= vol_mult else 0.0
        res.meta["vol_ratio"] = round(vol_ratio, 2)

        # 4. ADX trend strength --------------------------------------------
        if cfg.USE_ADX_FILTER:
            adx_val = float(adx(df, cfg.ADX_LENGTH).iloc[-1])
            res.scores["adx"] = 1.0 if adx_val > adx_min else 0.0
        else:
            adx_val = 0.0
            res.scores["adx"] = 1.0
        res.meta["adx_value"] = round(adx_val, 2)
        # Passed the threshold but still weak: traded, tagged, ranked last.
        res.meta["adx_low"] = bool(cfg.USE_ADX_FILTER and adx_val > adx_min
                                   and adx_val <= cfg.ADX_LOW_TAG)

        # 5. RSI confluence -------------------------------------------------
        if cfg.USE_RSI_FILTER:
            rsi_val = float(rsi(df["close"], cfg.RSI_LENGTH).iloc[-1])
            ok = rsi_val > cfg.RSI_LONG_MIN if direction == "LONG" else rsi_val < cfg.RSI_SHORT_MAX
            res.scores["rsi"] = 1.0 if ok else 0.0
        else:
            rsi_val = 50.0
            res.scores["rsi"] = 1.0
        res.meta["rsi_value"] = round(rsi_val, 2)
        # 5b. Exhaustion cap: a short into RSI 21 or a long into RSI 80 is
        # usually entering the end of the move (ICICIGI, 12-Oct: -1R).
        if cfg.RSI_EXHAUSTION_FILTER and cfg.USE_RSI_FILTER:
            if direction == "LONG" and rsi_val > cfg.RSI_LONG_MAX:
                res.reason = f"RSI {rsi_val:.1f} above {cfg.RSI_LONG_MAX:.0f} - move already stretched"
                return res
            if direction == "SHORT" and rsi_val < cfg.RSI_SHORT_MIN:
                res.reason = f"RSI {rsi_val:.1f} below {cfg.RSI_SHORT_MIN:.0f} - move already stretched"
                return res

        # 6. Liquidity sweep -------------------------------------------------
        res.scores["sweep"] = 1.0 if self._check_sweep(df, direction) else 0.0

        # 7. Market structure ------------------------------------------------
        res.scores["structure"] = 1.0 if self._check_structure(df, direction) else 0.0

        # 8. Open interest buildup -------------------------------------------
        res.scores["oi"] = self._score_oi(oi, direction)
        res.meta["oi_change_pct"] = round(float(oi.get("change_pct", 0.0)), 3) if oi else 0.0

        # 9. Higher-timeframe alignment ---------------------------------------
        res.scores["htf"] = self._score_htf(htf, direction, close)

        # Optional second-candle confirmation (off by default - the spec asks
        # for entry on the breakout bar, not one bar later).
        if cfg.USE_SECOND_CANDLE_FILTER and len(df) > 1:
            prev = df.iloc[-2]
            ok = close > prev["close"] if direction == "LONG" else close < prev["close"]
            res.scores["second_candle"] = 1.0 if ok else 0.0

        # ---- verdict --------------------------------------------------------
        # Composite is computed over the SOFT factors only. Hard-fail factors
        # are 1.0 on every recorded signal, so including them just adds a
        # constant and compresses the usable range.
        weights = cfg.FACTOR_WEIGHTS
        soft = {k: w for k, w in weights.items() if k not in cfg.HARD_FAIL_FACTORS}
        soft_total = sum(soft.values()) or 1.0
        composite = sum(res.scores.get(k, 0.0) * w for k, w in soft.items()) / soft_total
        res.scores["composite"] = round(composite, 3)
        res.scores["composite_all"] = round(
            sum(res.scores.get(k, 0.0) * w for k, w in weights.items())
            / (sum(weights.values()) or 1.0), 3)

        hard_fails = [k for k in cfg.HARD_FAIL_FACTORS if res.scores.get(k, 0.0) < 1.0]
        if hard_fails:
            res.reason = "Failed: " + ", ".join(hard_fails)
            return res

        if composite < min_composite:
            res.reason = f"Composite {composite:.2f} < {min_composite:.2f}"
            return res

        # 13 Dec 2026 switches, checked last so the existing reject reasons
        # and counts stay as they were: these only remove setups that would
        # otherwise have passed.
        review_why = self._review_gates(review, direction, symbol)
        if review_why:
            res.reason = review_why
            return res

        res.passed = True
        res.reason = "PASSED"
        return res

    # ------------------------------------------------------------------ #
    def _review_measures(self, df: pd.DataFrame, base: pd.DataFrame, htf: Optional[pd.DataFrame],
                         direction: str, close: float, hi: float, lo: float,
                         in_play: Optional[Dict], res: "FilterResult") -> Dict:
        """
        Numbers for the 13 Dec 2026 gates, also written to res.meta so the
        ledger keeps them for later analysis:
          extension_atr  breakout close beyond the coil range, in ATRs
          bar_range_atr  breakout candle high-low, in ATRs
                         (ATR = ATR(ATR_LENGTH) of the HTF bars - the atr_htf
                         the stop uses - or of the squeeze bars without HTF)
          sqz_mom / sqz_mom_prev  squeeze momentum, last two completed squeeze
                         bars (only computed when SQZ_MOM_MODE is on)
          rvol_day / move_atr     copied from `in_play`
        """
        cfg = self.cfg
        out: Dict = {}
        src = htf if (htf is not None and len(htf) >= cfg.ATR_LENGTH + 2) else base
        try:
            a = float(atr(src, cfg.ATR_LENGTH).iloc[-1])
        except Exception:
            a = float("nan")
        if a > 0:                                    # False for NaN
            bar = df.iloc[-1]
            beyond = (close - hi) if direction == "LONG" else (lo - close)
            out["extension_atr"] = beyond / a
            out["bar_range_atr"] = (float(bar["high"]) - float(bar["low"])) / a
            res.meta["extension_atr"] = round(out["extension_atr"], 3)
            res.meta["bar_range_atr"] = round(out["bar_range_atr"], 3)
        if (getattr(cfg, "SQZ_MOM_MODE", "off") or "off") != "off" and len(base) >= 2:
            mom = squeeze_momentum(base, cfg.KC_LENGTH)
            m0, m1 = float(mom.iloc[-1]), float(mom.iloc[-2])
            if math.isfinite(m0) and math.isfinite(m1):
                out["sqz_mom"], out["sqz_mom_prev"] = m0, m1
                res.meta["sqz_mom"] = round(m0, 4)
                res.meta["sqz_mom_prev"] = round(m1, 4)
        for k in ("rvol_day", "move_atr"):
            if in_play and in_play.get(k) is not None:
                out[k] = float(in_play[k])
                res.meta[k] = round(out[k], 3)
        return out

    def _review_gates(self, m: Dict, direction: str, symbol: Optional[str]) -> Optional[str]:
        """The 13 Dec 2026 switches (all off by default). None = allowed."""
        cfg = self.cfg
        is_index = bool(symbol) and cfg.is_index(symbol)
        if getattr(cfg, "IN_PLAY_FILTER", False) and not is_index:
            rv, mv = m.get("rvol_day"), m.get("move_atr")
            if rv is None or mv is None:
                return "Not in play: too little volume history"
            if rv < cfg.IN_PLAY_MIN_RVOL:
                return f"Not in play: RVOL {rv:.2f} < {cfg.IN_PLAY_MIN_RVOL:.2f}"
            if mv < cfg.IN_PLAY_MIN_MOVE_ATR:
                return f"Not in play: move {mv:.2f} ATR < {cfg.IN_PLAY_MIN_MOVE_ATR:.2f}"
        mode = getattr(cfg, "SQZ_MOM_MODE", "off") or "off"
        if mode != "off":
            m0, m1 = m.get("sqz_mom"), m.get("sqz_mom_prev")
            if m0 is None:
                return "Squeeze momentum unavailable"
            sign = 1.0 if direction == "LONG" else -1.0
            if sign * m0 <= 0:
                return f"Squeeze momentum {m0:.2f} against the {direction}"
            if mode == "rising" and sign * (m0 - m1) <= 0:
                return f"Squeeze momentum not building ({m1:.2f} -> {m0:.2f})"
        ext_cap = getattr(cfg, "EXT_MAX_ATR", 0.0) or 0.0
        bar_cap = getattr(cfg, "EXT_MAX_BAR_ATR", 0.0) or 0.0
        if ext_cap > 0 or bar_cap > 0:
            ext, bar = m.get("extension_atr"), m.get("bar_range_atr")
            if ext is None or bar is None:
                return "Extension check: ATR unavailable"
            if ext_cap > 0 and ext > ext_cap:
                return f"Breakout already {ext:.2f} ATR beyond the range (cap {ext_cap:.2f})"
            if bar_cap > 0 and bar > bar_cap:
                return f"Breakout candle {bar:.2f} ATR wide (cap {bar_cap:.2f})"
        return None

    # ------------------------------------------------------------------ #
    def _first_break(self, df: pd.DataFrame, base: pd.DataFrame, res: "FilterResult"):
        """
        Steps 1-2 under BREAKOUT_MODE=first_break (see indicators.breakout_states).
        Fills res.meta / res.scores / res.direction. Returns res when the bar is
        rejected, None when it is an actionable first breakout.
        """
        cfg = self.cfg
        latest = df.iloc[-1]
        chosen = None
        # 5-minute bars to replay: enough to see every break inside the coil
        # memory. Sized for 15m bars (3 x 5m each) unless FIRST_BREAK_FULL_MEMORY,
        # which sizes it from the squeeze bars' own length (12 for 1-hour bars).
        per = 3
        if getattr(cfg, "FIRST_BREAK_FULL_MEMORY", False) and len(base) > 1:
            ts = pd.to_datetime(base["timestamp"])
            d = ts.diff()[ts.dt.normalize() == ts.shift().dt.normalize()]
            step = d[d > pd.Timedelta(0)].min() if len(d) else None
            per = max(3, int(step / pd.Timedelta(minutes=5))) if step is not None and not pd.isna(step) else 75
        n5 = cfg.COIL_MEMORY_BARS * per + 60
        for name, in_sqz, sqz_dur, fired in compression_setups(base, cfg):
            st = breakout_states(base, df.iloc[-n5:], in_sqz, sqz_dur,
                                 cfg.MIN_SQUEEZE_BARS, cfg.COIL_MEMORY_BARS,
                                 cfg.BREAKOUT_VALID_BARS, cfg.SQUEEZE_RANGE_MAX_BARS,
                                 one_break=bool(getattr(cfg, "ONE_BREAK_PER_COIL", False)),
                                 session_rearm=bool(getattr(cfg, "SESSION_REARM", False))).iloc[-1]
            rank = {"breakout": 0, "stale": 1, "inside": 2, "compressing": 3, "none": 4}[st["state"]]
            if chosen is None or rank < chosen[0]:
                chosen = (rank, name, st, in_sqz, sqz_dur, fired)
            if rank == 0:
                break
        _, name, st, in_sqz, sqz_dur, fired = chosen
        state = st["state"]
        coil_start = int(st["coil_start"])
        started = (pd.Timestamp(base["timestamp"].iloc[coil_start])
                   if coil_start >= 0 else None)
        hi = float(st["hi"]) if not pd.isna(st["hi"]) else None
        lo = float(st["lo"]) if not pd.isna(st["lo"]) else None
        res.meta.update({
            "setup": name, "squeeze_tf": cfg.SQUEEZE_TIMEFRAME,
            "in_squeeze": bool(in_sqz.iloc[-1]), "squeeze_bars": int(st["coil_bars"]),
            "bars_since_fire": int(min(bars_since(fired), 9999)),
            "squeeze_high": round(hi, 2) if hi is not None else None,
            "squeeze_low": round(lo, 2) if lo is not None else None,
            "close": float(latest["close"]), "bar_high": float(latest["high"]),
            "bar_low": float(latest["low"]), "bar_time": str(latest["timestamp"]),
            "coil_state": state,
        })
        if started is not None:
            res.meta["squeeze_start"] = started.strftime("%d-%m %H:%M")
            res.meta["_started"] = started
        if int(st["break_i"]) >= 0:
            bi = len(df) - 1 - int(st["bars_since_break"])
            res.meta["breakout_at"] = str(df["timestamp"].iloc[bi])
        if state in ("none", "compressing"):
            res.scores["squeeze"] = 0.0
            res.reason = (f"Still compressing ({int(st['coil_bars'])}/{cfg.MIN_SQUEEZE_BARS} "
                          f"{cfg.SQUEEZE_TIMEFRAME} bars)" if state == "compressing"
                          else "No squeeze in memory")
            return res
        res.scores["squeeze"] = 1.0
        if state == "inside":
            res.scores["direction"] = 0.0
            res.reason = f"Close {float(latest['close']):.2f} inside squeeze range {lo:.2f}-{hi:.2f}"
            return res
        if state == "stale":
            res.scores["direction"] = 0.0
            res.reason = (f"Breakout began {pd.Timestamp(res.meta['breakout_at']):%H:%M}, more than "
                          f"{cfg.BREAKOUT_VALID_BARS} bars ago - not chasing")
            return res
        res.direction = "LONG" if int(st["side"]) > 0 else "SHORT"
        res.scores["direction"] = 1.0
        if cfg.REQUIRE_INTRADAY_SQUEEZE and started is not None \
                and started.date() != pd.Timestamp(latest["timestamp"]).date():
            res.scores["squeeze"] = 0.0
            res.reason = f"Squeeze spans the previous session (began {started:%d-%m %H:%M})"
            return res
        return None

    def _check_sweep(self, df: pd.DataFrame, direction: str) -> bool:
        """
        A sweep is a wick through a level that was set *before* the candles we
        are inspecting, followed by a close back on the right side of it.

        The reference level therefore has to come from an earlier window than
        the candidate candles, otherwise the test compares a window's low
        against its own minimum and can never be true.
        """
        cand_n = max(1, self.cfg.SWEEP_MAX_BARS)
        ref_n = max(2, self.cfg.SWEEP_LOOKBACK)
        # 19 Dec 2026 study: most live "sweeps" came from the 09:15 candle, often
        # measured against the previous session's last bars (an opening range,
        # not a stop hunt). SWEEP_SESSION_ONLY: reference and candidate bars must
        # be from today's session. SWEEP_SKIP_OPEN: the 09:15 bar can't be a sweep.
        if getattr(self.cfg, "SWEEP_SESSION_ONLY", False) and len(df):
            ts = pd.to_datetime(df["timestamp"])
            df = df[ts.dt.date == ts.iloc[-1].date()]
        if len(df) < cand_n + ref_n + 1:
            return False
        if getattr(self.cfg, "SWEEP_SKIP_OPEN", False):
            ts = pd.to_datetime(df["timestamp"])
            is_open = (ts.dt.hour == 9) & (ts.dt.minute == 15)
            df = df.assign(_open=is_open.values)

        ref = df.iloc[-(cand_n + ref_n):-cand_n]
        candidates = df.iloc[-cand_n:]

        if direction == "LONG":
            level = float(ref["low"].min())
            for _, bar in candidates.iterrows():
                if bar.get("_open", False):
                    continue
                if bar["low"] < level <= bar["close"]:
                    return True
        else:
            level = float(ref["high"].max())
            for _, bar in candidates.iterrows():
                if bar.get("_open", False):
                    continue
                if bar["high"] > level >= bar["close"]:
                    return True
        return False

    def _check_structure(self, df: pd.DataFrame, direction: str) -> bool:
        """Break of the most recent confirmed swing in the trade's direction."""
        n = self.cfg.SWING_N
        if len(df) < n * 2 + 2:
            return False
        sh, sl = swing_points(df, n)
        # The last n bars can't be confirmed swings yet - ignore them.
        sh, sl = sh.iloc[:-n], sl.iloc[:-n]
        close = float(df.iloc[-1]["close"])

        if direction == "LONG":
            idx = sh[sh].index
            if len(idx) == 0:
                return False
            return close > float(df.loc[idx[-1], "high"])
        idx = sl[sl].index
        if len(idx) == 0:
            return False
        return close < float(df.loc[idx[-1], "low"])

    def _gap_reason(self, df: pd.DataFrame, base: pd.DataFrame, direction: str,
                    hi: float, lo: float, started) -> Optional[str]:
        """
        Reject when the squeeze began before today and today's first bar
        opened more than GAP_MAX_ATR x ATR beyond the range in the trade's
        direction. Measured with the squeeze timeframe's ATR.
        """
        stamps = pd.to_datetime(df["timestamp"])
        today = stamps.iloc[-1].normalize()
        if pd.Timestamp(started).normalize() >= today:
            return None                      # coil built today - no gap question
        todays = df[stamps >= today]
        if todays.empty:
            return None
        day_open = float(todays["open"].iloc[0])
        try:
            atr_val = float(atr(base, self.cfg.ATR_LENGTH).iloc[-1])
        except Exception:
            return None
        if atr_val <= 0:
            return None
        limit = self.cfg.GAP_MAX_ATR * atr_val
        gapped = ((direction == "LONG" and day_open > hi + limit)
                  or (direction == "SHORT" and day_open < lo - limit))
        mode = str(getattr(self.cfg, "GAP_MODE", "reject") or "reject").lower()
        if gapped and mode == "first":
            return None                      # judged on closed candles like any breakout
        if gapped and mode == "wait1":
            if len(todays) <= 1:
                return (f"Gap open {day_open:.2f} beyond the squeeze range "
                        f"{lo:.2f}-{hi:.2f} - waiting for the first candle to settle")
            return None
        if direction == "LONG" and day_open > hi + limit:
            return (f"Gap-up open {day_open:.2f} already {day_open - hi:.2f} above the "
                    f"squeeze high {hi:.2f} - breakout happened overnight")
        if direction == "SHORT" and day_open < lo - limit:
            return (f"Gap-down open {day_open:.2f} already {lo - day_open:.2f} below the "
                    f"squeeze low {lo:.2f} - breakout happened overnight")
        return None

    def _score_oi(self, oi: Optional[Dict], direction: str) -> float:
        """
        Long buildup  = price up   + OI up.
        Short buildup = price down + OI up.
        Rising OI confirms new positions in both directions; falling OI on a
        breakout is short covering / long unwinding, which is weaker.
        """
        if not self.cfg.USE_OI_FILTER:
            return 1.0
        if getattr(self.cfg, "OI_SCORE_NEUTRAL", False):
            # Same 0.5 the backtest gives (it has no OI history), so live
            # chooses the trades the backtest tested (13 Dec 2026).
            return 0.5
        if not oi or oi.get("change_pct") is None:
            return 0.0  # unknown contributes nothing - it is not evidence
        change = float(oi["change_pct"])
        if change >= self.cfg.MIN_OI_CHANGE_PCT:
            return 1.0
        if change <= -self.cfg.MIN_OI_CHANGE_PCT:
            return 0.0
        return 0.5

    def _score_htf(self, htf: pd.DataFrame, direction: str, close: float) -> float:
        if not self.cfg.HTF_ALIGNMENT:
            return 1.0
        if htf is None or len(htf) < self.cfg.HTF_EMA_LEN + 2:
            return 0.0  # no data is not confirmation
        htf_ema = float(ema(htf["close"], self.cfg.HTF_EMA_LEN).iloc[-1])
        htf_close = float(htf["close"].iloc[-1])
        if direction == "LONG":
            return 1.0 if htf_close > htf_ema else 0.0
        return 1.0 if htf_close < htf_ema else 0.0
