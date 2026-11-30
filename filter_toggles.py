"""
Dashboard on/off switches for the hard filters (30 Nov 2026, user request).

Each switch is per track ("15m" live scanner, "1h" One Hour paper track).
The default of every switch is what config says (env / code defaults), so
with no switch touched the scanner behaves exactly as before. A switch
flipped on the dashboard is stored in Redis (key "filters:override") and
read by the worker at the start of each check, cached for a few seconds.

Not switchable on purpose: direction (close beyond the range) and the
squeeze itself - without them there is no setup to trade.
"""
import contextlib
import json
import logging
import time
from typing import Dict, List, Optional

from clock import now_naive
from config import cfg

logger = logging.getLogger(__name__)

TRACKS = ("15m", "1h")
REDIS_KEY = "filters:override"

# key, label, one-line help
TOGGLES: List[Dict] = [
    {"key": "volume", "label": "Volume", "help": "Breakout volume >= 2x average (indices 1.5x)"},
    {"key": "adx", "label": "ADX", "help": "ADX above 18 - there is a trend"},
    {"key": "rsi_cap", "label": "RSI cap", "help": "No CALL with RSI > 75, no PUT with RSI < 25"},
    {"key": "gap", "label": "Gap-open filter", "help": "No signal if today's open is already beyond the range"},
    {"key": "min_score", "label": "Minimum score", "help": "Score >= 0.75 stocks / 0.70 indices"},
    {"key": "vix", "label": "VIX filter", "help": "Skip days when INDIA VIX is in the lowest 25% of 6 months"},
    {"key": "trend60", "label": "60-day trend", "help": "CALL only if up over 60 sessions, PUT only if down"},
]
KEYS = [t["key"] for t in TOGGLES]


DEFAULTS_KEY = "filters:defaults"
_pub = {"at": 0.0}


def local_defaults(track: str) -> Dict[str, bool]:
    one_hour = track == "1h"
    return {
        "volume": "volume" in cfg.HARD_FAIL_FACTORS,
        "adx": "adx" in cfg.HARD_FAIL_FACTORS,
        "rsi_cap": bool(cfg.ONEHOUR_RSI_CAP if one_hour else cfg.RSI_EXHAUSTION_FILTER),
        "gap": bool(cfg.GAP_FILTER),
        "min_score": True,
        "vix": bool(cfg.REGIME_FILTERS and (cfg.VIX_PCT_MIN_1H if one_hour else cfg.VIX_PCT_MIN_15M)),
        "trend60": bool(cfg.REGIME_FILTERS and (cfg.TREND_DAYS_1H if one_hour else cfg.TREND_DAYS_15M)),
    }


def publish_defaults() -> None:
    """Worker only: publish its config defaults, so the web service (which
    does not carry every worker variable) shows the right ones."""
    now = time.monotonic()
    if now - _pub["at"] < 60:
        return
    _pub["at"] = now
    import livestate
    data = {t: local_defaults(t) for t in TRACKS}
    livestate._safe(lambda c: c.set(DEFAULTS_KEY, json.dumps(data), ex=7 * 86400))


_dcache: Dict = {"at": -1e9, "data": None}


def defaults(track: str) -> Dict[str, bool]:
    """The worker's defaults when it has published them, else this process's."""
    now = time.monotonic()
    if now - _dcache["at"] > 30:
        import livestate
        raw = livestate._safe(lambda c: c.get(DEFAULTS_KEY), None)
        try:
            _dcache["data"] = json.loads(raw) if raw else None
        except (TypeError, ValueError):
            _dcache["data"] = None
        _dcache["at"] = now
    d = local_defaults(track)
    pub = (_dcache["data"] or {}).get(track) or {}
    for k, v in pub.items():
        if k in d:
            d[k] = bool(v)
    return d


# ------------------------------------------------------------ storage -- #
_cache: Dict = {"at": 0.0, "data": None}
_last_logged: Optional[str] = None


def read_overrides(max_age: float = 5.0) -> Dict:
    """{"15m": {key: bool}, "1h": {...}, "by": .., "at": ..} - {} without Redis."""
    now = time.monotonic()
    if _cache["data"] is not None and now - _cache["at"] < max_age:
        return _cache["data"]
    import livestate
    raw = livestate._safe(lambda c: c.get(REDIS_KEY), None)
    try:
        data = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        data = {}
    _cache.update(at=now, data=data)
    global _last_logged
    sig = json.dumps({t: data.get(t, {}) for t in TRACKS}, sort_keys=True)
    if sig != _last_logged:
        if _last_logged is not None or any(data.get(t) for t in TRACKS):
            logger.warning("[Toggles] Dashboard filter switches now: %s (by %s at %s)",
                           summary(data) or "all at defaults", data.get("by"), data.get("at"))
        _last_logged = sig
    return data


def state(track: str, overrides: Optional[Dict] = None) -> Dict[str, bool]:
    s = defaults(track)
    ov = (overrides if overrides is not None else read_overrides()).get(track, {}) or {}
    for k, v in ov.items():
        if k in s:
            s[k] = bool(v)
    return s


def summary(data: Dict) -> str:
    parts = []
    for t in TRACKS:
        d = defaults(t)
        for k, v in (data.get(t) or {}).items():
            if k in d and bool(v) != d[k]:
                parts.append(f"{t} {k} {'ON' if v else 'OFF'}")
    return ", ".join(parts)


def set_toggle(track: str, key: str, on: Optional[bool], who: str = "dashboard") -> bool:
    """on=None resets that switch to its default; key='*' resets the track."""
    import livestate
    if track not in TRACKS or (key != "*" and key not in KEYS):
        raise ValueError("unknown track or filter")

    def go(c):
        raw = c.get(REDIS_KEY)
        data = json.loads(raw) if raw else {}
        tr = dict(data.get(track) or {})
        if key == "*":
            tr = {}
        elif on is None:
            tr.pop(key, None)
        else:
            tr[key] = bool(on)      # stored explicitly: web and worker defaults may differ
        data[track] = tr
        data["by"], data["at"] = who, now_naive().isoformat(timespec="seconds")
        c.set(REDIS_KEY, json.dumps(data))
        return True

    ok = bool(livestate._safe(go, False))
    if ok:
        _cache["data"] = None
        livestate.publish("filter_toggle", {"track": track, "filter": key, "on": on, "by": who})
    return ok


def view() -> Dict:
    """Everything the dashboard needs to draw the switches."""
    import livestate
    redis_ok = livestate.client() is not None
    data = read_overrides(max_age=0) if redis_ok else {}
    out = {"redis": redis_ok, "by": data.get("by"), "at": data.get("at"), "tracks": {}}
    for t in TRACKS:
        d, s = defaults(t), state(t, data)
        out["tracks"][t] = [dict(tg, on=s[tg["key"]], default=d[tg["key"]],
                                 changed=s[tg["key"]] != d[tg["key"]]) for tg in TOGGLES]
    out["changed"] = sum(1 for t in TRACKS for r in out["tracks"][t] if r["changed"])
    return out


# ---------------------------------------------------------- applying -- #
@contextlib.contextmanager
def applied(one_hour: bool):
    """
    Apply the switches to cfg around the (synchronous) filter checks. Must
    sit inside one_hour_rules() for the One Hour track so a switch wins over
    the track's own settings.
    """
    if not one_hour:            # not inside one_hour_rules, so cfg is untouched here
        publish_defaults()
    s = state("1h" if one_hour else "15m")
    changes = {
        "HARD_FAIL_SKIP": [k for k in ("volume", "adx") if not s[k]],
        "RSI_EXHAUSTION_FILTER": s["rsi_cap"],
        "GAP_FILTER": s["gap"],
        "SKIP_MIN_COMPOSITE": not s["min_score"],
    }
    saved = {k: getattr(cfg, k, None) for k in changes}
    try:
        for k, v in changes.items():
            setattr(cfg, k, v)
        yield s
    finally:
        for k, v in saved.items():
            setattr(cfg, k, v)
