"""
Second tab of this dashboard: the Nifty / Bank Nifty fixed points bot.

That bot runs in its own Railway project (Banknifty_option_strategy_5thNov)
and serves its own page. This module shows the same page at /fixed on THIS
dashboard, so both projects sit behind one link:

  GET  /fixed                  the fixed points bot's page, re-pointed at /fixed/api
  GET  /fixed/api/state        its live JSON (polled every 5 s by that page)
  GET  /fixed/api/trades       its trade history
  GET  /fixed/backtest.csv     its last backtest
  POST /fixed/api/pause        only when FIXED_POINTS_CONTROLS=true
  POST /fixed/api/squareoff    only when FIXED_POINTS_CONTROLS=true

Everything is fetched server-to-server. The other bot's DASHBOARD_TOKEN
(FIXED_POINTS_TOKEN here) is sent as a header and never reaches the browser.
Nothing on the other bot changes: if this tab breaks, that bot keeps trading
and its own link keeps working.
"""
import csv
import html as _html
import io
import logging
import re
import time
from datetime import date, datetime
from typing import Optional

import httpx
import jinja2
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from config import cfg

logger = logging.getLogger(__name__)

UPSTREAM_TIMEOUT = httpx.Timeout(8.0, connect=5.0)
STATE_CACHE_SECONDS = 3.0      # the page and the overview strip both poll /api/state
_state_cache: dict = {"at": 0.0, "data": None}


def enabled() -> bool:
    return bool(cfg.FIXED_POINTS_URL)


def _headers(extra: Optional[dict] = None) -> dict:
    h = {"User-Agent": "bb-combined-dashboard"}
    if cfg.FIXED_POINTS_TOKEN:
        h["X-Dashboard-Token"] = cfg.FIXED_POINTS_TOKEN
    if extra:
        h.update(extra)
    return h


async def _get(path: str, timeout=UPSTREAM_TIMEOUT) -> httpx.Response:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        return await client.get(cfg.FIXED_POINTS_URL + path, headers=_headers())


_tabs_env = jinja2.Environment(loader=jinja2.FileSystemLoader("templates"), autoescape=True)


async def fetch_state():
    """(state dict, None) or (None, error text). Cached for a few seconds: the
    page, the Live-page strip and the feed pill all ask for it."""
    if not enabled():
        return None, "FIXED_POINTS_URL not set"
    now = time.monotonic()
    if _state_cache["data"] is not None and now - _state_cache["at"] <= STATE_CACHE_SECONDS:
        return _state_cache["data"], None
    try:
        r = await _get("/api/state")
    except httpx.HTTPError as exc:
        return None, f"fixed points bot not reachable: {type(exc).__name__}"
    if r.status_code != 200:
        return None, f"fixed points bot answered HTTP {r.status_code}"
    try:
        data = r.json()
    except ValueError:
        return None, "fixed points bot sent invalid JSON"
    _state_cache.update(at=now, data=data)
    return data, None


async def fetch_trades():
    """(trades payload, None) or (None, error text): every trade that bot has stored, with P&L
    after charges, gross, charges and slippage per trade (its /api/trades)."""
    if not enabled():
        return None, "FIXED_POINTS_URL not set"
    try:
        r = await _get("/api/trades", timeout=httpx.Timeout(20.0, connect=5.0))
    except httpx.HTTPError as exc:
        return None, f"not reachable: {type(exc).__name__}"
    if r.status_code != 200:
        return None, f"answered HTTP {r.status_code}"
    try:
        return r.json(), None
    except ValueError:
        return None, "sent invalid JSON"


def _side(t: dict) -> str:
    s = (t.get("side") or "").upper()
    return {"CE": "CALL", "PE": "PUT"}.get(s, s)


def pnl_view(f, payload: Optional[dict], state: Optional[dict] = None, err: Optional[str] = None) -> dict:
    """The Signals & P&L page for the fixed points bot: same shape as pnl_report.build()
    ({filter, summary, chart, rows}) so the template and /api/pnl treat both alike.
    P&L is that bot's figure after charges; one row per trade."""
    from pnl_report import _bucket
    f.normalise()
    if err:
        f.errors.append(f"Nifty/BNF fixed points bot: {err}")
    start, end = f.window()
    rows = []
    for t in (payload or {}).get("trades") or []:
        try:
            d = date.fromisoformat(t.get("day") or "")
        except ValueError:
            continue
        at = datetime.combine(d, datetime.min.time())
        if (start and at < start) or (end and at >= end):
            continue
        if f.index != "all" and (t.get("index") or "").upper() != f.index:
            continue
        side = _side(t)
        if f.side != "all" and side != f.side:
            continue
        closed = t.get("status") == "CLOSED" and t.get("pnl") is not None
        if f.result == "open" and closed or f.result in ("win", "loss") and not closed:
            continue
        if f.result == "win" and t["pnl"] <= 0 or f.result == "loss" and t["pnl"] > 0:
            continue
        rows.append(dict(t, side=side, closed=closed, date=d))
    done = sorted((r for r in rows if r["closed"]), key=lambda r: (r["day"], r.get("out") or ""))
    vals = [float(r["pnl"]) for r in done]
    wins, losses = [v for v in vals if v > 0], [v for v in vals if v <= 0]
    gross_win, gross_loss = sum(wins), -sum(losses)
    series: dict = {}
    for r, v in zip(done, vals):
        b = series.setdefault(_bucket(r["date"], f.group), {"pnl": 0.0, "trades": 0, "wins": 0})
        b["pnl"] += v
        b["trades"] += 1
        b["wins"] += 1 if v > 0 else 0
    labels = sorted(series)
    running, cum = 0.0, []
    for k in labels:
        running += series[k]["pnl"]
        cum.append(round(running, 2))
    eq = peak = max_dd = 0.0
    for v in vals:
        eq += v
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)
    s_in = [r["slip_in"] for r in done if r.get("slip_in") is not None]
    s_out = [r["slip_out"] for r in done if r.get("slip_out") is not None]
    slip_rs = sum(((r.get("slip_in") or 0) + (r.get("slip_out") or 0)) * (r.get("qty") or 0) for r in done)
    stats = (state or {}).get("stats") or {}
    summary = {
        "signals": len(rows), "closed": len(done), "open": len(rows) - len(done),
        "wins": len(wins), "losses": len(losses),
        "win_rate": round(len(wins) / len(done) * 100, 1) if done else None,
        "net": round(sum(vals), 2),
        "gross": round(sum(float(r.get("gross") or 0) for r in done), 2),
        "charges": round(sum(float(r.get("charges") or 0) for r in done), 2),
        "charges_est": any(r.get("charges_est") for r in done),
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss else None,
        "avg_win": round(gross_win / len(wins), 2) if wins else None,
        "avg_loss": round(-gross_loss / len(losses), 2) if losses else None,
        "best": round(max(vals), 2) if vals else None, "worst": round(min(vals), 2) if vals else None,
        "max_drawdown": round(max_dd, 2),
        "slip_n": max(len(s_in), len(s_out)),
        "slip_in_avg": round(sum(s_in) / len(s_in), 2) if s_in else None,
        "slip_out_avg": round(sum(s_out) / len(s_out), 2) if s_out else None,
        "slip_rs": round(slip_rs, 2),
        "open_mtm": round(float(stats.get("unrealized") or 0), 2),
        "today_pnl": stats.get("day_pnl"),
        "mode": (state or {}).get("mode"),
    }
    chart = {
        "labels": labels,
        "pnl": [round(series[k]["pnl"], 2) for k in labels],
        "trades": [series[k]["trades"] for k in labels],
        "win_rate": [round(series[k]["wins"] / series[k]["trades"] * 100, 1) for k in labels],
        "cumulative": cum,
    }
    rows.sort(key=lambda r: (r["day"], r.get("in") or ""), reverse=True)
    for r in rows:
        r.pop("date", None)
    return {"filter": f, "summary": summary, "chart": chart, "rows": rows}


CSV_COLUMNS = ["day", "in", "out", "index", "side", "option", "qty", "signal", "entry", "slip_in", "exit_ref",
               "exit", "slip_out", "target", "target2", "target3", "reached", "status", "reason", "gross",
               "charges", "pnl", "mode"]


def trades_csv(payload: Optional[dict]) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow([c if c != "pnl" else "net_pnl" for c in CSV_COLUMNS])
    for t in sorted((payload or {}).get("trades") or [], key=lambda t: (t.get("day") or "", t.get("in") or "")):
        w.writerow(["" if t.get(c) is None else (_side(t) if c == "side" else t.get(c)) for c in CSV_COLUMNS])
    return out.getvalue()


IDLE_PHASES = ("starting", "waiting", "closed", "holiday", "backtest")


async def feed_status() -> dict:
    """Which broker feeds the fixed points bot, and whether it is connected."""
    data, err = await fetch_state()
    if err:
        return {"broker": "5paisa", "state": "down", "text": "5paisa · bot not reachable", "detail": err}
    mode = data.get("mode") or ""
    phase = data.get("phase_label") or data.get("phase") or ""
    if data.get("login_ok"):
        bits = [b for b in (data.get("client"), f"login {data['login_at']}" if data.get("login_at") else "",
                            mode, phase) if b]
        return {"broker": "5paisa", "state": "ok", "text": "5paisa · connected", "detail": " · ".join(bits)}
    idle = (data.get("phase") or "") in IDLE_PHASES
    return {"broker": "5paisa", "state": "idle" if idle else "down",
            "text": "5paisa · not connected" + (f" ({phase.lower()})" if idle and phase else ""),
            "detail": " · ".join(b for b in (mode, phase, data.get("last_error") or "") if b)}


def nav_html(token: Optional[str], active: str = "fixed") -> str:
    """The same coloured tab bar as every other page (templates/_tabs.html)."""
    return _tabs_env.get_template("_tabs.html").render(
        tab=active, token=token or "", fixed_points_on=enabled(),
        option_squeeze_on=bool(cfg.OPTION_SQUEEZE_URL))


def rewrite_page(raw: str, token: Optional[str]) -> str:
    """Point the other bot's page at /fixed/* and add the tab bar."""
    page = raw.replace('"/api/', '"/fixed/api/').replace('"/backtest.csv"', '"/fixed/backtest.csv"')
    page = re.sub(r"<title>.*?</title>", "<title>Nifty/BNF Fixed Points · Combined dashboard</title>",
                  page, count=1, flags=re.S)
    # The other bot's own banner tells you to set DASHBOARD_TOKEN on it; here
    # the buttons are governed by FIXED_POINTS_CONTROLS on this service.
    page = page.replace(
        "View-only: set <code>DASHBOARD_TOKEN</code> in Railway to protect this page and enable the "
        "Pause / Square-off buttons.",
        "View-only here. Set <code>FIXED_POINTS_CONTROLS=true</code> on the BB <b>web</b> service "
        "to use Pause / Square-off.")   # no apostrophes: this lands inside a '...' JS string
    # a little tighter so the header fits on one line under the tab bar
    compact = ("<style>header{gap:8px;padding-bottom:10px;margin-bottom:12px}"
               ".banner{padding:7px 11px;margin-bottom:8px}</style>")
    page = page.replace("</head>", compact + "</head>", 1)
    # class="embed": that page switches to its compact layout (small cards, notes instead of banners)
    # and points its trade history to Signals & P&L here (/pnl?strategy=fixed)
    page = re.sub(r"<body([^>]*)>",
                  lambda m: (f"<body{m.group(1)}>" if "class=" in m.group(1) else f'<body class="embed"{m.group(1)}>')
                  + f"\n{nav_html(token)}", page, count=1)
    return page


def _error_page(title: str, detail: str, token: Optional[str], code: int = 502) -> HTMLResponse:
    body = (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        "<title>Nifty/BNF Fixed Points · Combined dashboard</title><style>"
        ":root{--ink:#11151b;--panel:#171d25;--panel-2:#1d242e;--rule:#2b3540;--text:#e4e8ec;"
        "--muted:#8593a1;--faint:#5c6875;--hold:#e0a53c;--cool:#6aa8ff}"
        "*{box-sizing:border-box;margin:0;padding:0}body{background:var(--ink);color:var(--text);"
        "font:13px/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;padding:18px 16px 60px;"
        "max-width:1180px;margin:0 auto}a{color:inherit}"
        ".lbl{font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:var(--faint)}"
        ".btn{font:inherit;font-size:11px;letter-spacing:.08em;text-transform:uppercase;background:var(--panel-2);"
        "color:var(--text);border:1px solid var(--rule);border-radius:2px;padding:5px 11px;text-decoration:none;"
        "display:inline-block}.btn.on{background:var(--cool);border-color:var(--cool);color:#0d1117}"
        ".banner{border:1px solid color-mix(in srgb,var(--hold) 45%,transparent);"
        "background:color-mix(in srgb,var(--hold) 8%,transparent);color:var(--hold);border-radius:3px;"
        "padding:12px 14px;overflow-wrap:anywhere}.banner p{color:var(--muted);margin-top:6px}"
        "code{color:var(--text)}</style></head><body>"
        f"{nav_html(token)}<div class=banner><b>{_html.escape(title)}</b><p>{detail}</p></div>"
        "</body></html>")
    return HTMLResponse(body, status_code=code, headers={"Cache-Control": "no-store"})


def build_router(require_token) -> APIRouter:
    router = APIRouter()

    @router.get("/fixed")
    async def fixed_page(token: Optional[str] = Query(default=None), _=Depends(require_token)):
        if not enabled():
            return _error_page("Fixed points tab is off",
                               "Set <code>FIXED_POINTS_URL</code> on this service to the fixed points "
                               "bot's Railway URL.", token, 503)
        try:
            r = await _get("/")
        except httpx.HTTPError as exc:
            logger.warning("[Fixed] page fetch failed: %s", exc)
            return _error_page("Fixed points bot not reachable",
                               f"Could not reach <code>{_html.escape(cfg.FIXED_POINTS_URL)}</code> "
                               f"({_html.escape(type(exc).__name__)}). The bot itself may be "
                               "redeploying - this page will work again once it is up.", token)
        if r.status_code == 401:
            return _error_page("Fixed points bot refused the password",
                               "That bot has a <code>DASHBOARD_TOKEN</code>. Copy the same value into "
                               "<code>FIXED_POINTS_TOKEN</code> on this (F&amp;O BB web) service.", token)
        if r.status_code != 200 or "text/html" not in r.headers.get("content-type", ""):
            return _error_page("Fixed points bot returned an error",
                               f"HTTP {r.status_code} from <code>/</code>. Check that bot's deploy logs.", token)
        page = HTMLResponse(rewrite_page(r.text, token), headers={"Cache-Control": "no-store"})
        if cfg.DASHBOARD_TOKEN and token == cfg.DASHBOARD_TOKEN:
            # the page drops ?token= from the address bar; its JSON polls need the cookie
            page.set_cookie("dash_token", token, httponly=True, samesite="lax", max_age=86400)
        return page

    @router.get("/fixed/api/state")
    async def fixed_state(_=Depends(require_token)):
        if not enabled():
            return JSONResponse({"error": "FIXED_POINTS_URL not set"}, status_code=503)
        data, err = await fetch_state()
        if err:
            # never pass a 401 through: that page reloads itself on 401, which would loop
            return JSONResponse({"error": err}, status_code=502)
        out = dict(data)
        out["controls_enabled"] = bool(data.get("controls_enabled")) and cfg.FIXED_POINTS_CONTROLS
        out["open_mode"] = False          # its "anyone with this link" banner is about the other URL
        return JSONResponse(out, headers={"Cache-Control": "no-store"})

    @router.get("/fixed/api/trades")
    async def fixed_trades(_=Depends(require_token)):
        if not enabled():
            return JSONResponse({"error": "FIXED_POINTS_URL not set"}, status_code=503)
        try:
            r = await _get("/api/trades", timeout=httpx.Timeout(20.0, connect=5.0))
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"not reachable: {type(exc).__name__}"}, status_code=502)
        if r.status_code != 200:
            return JSONResponse({"error": f"HTTP {r.status_code}"}, status_code=502)
        return Response(r.content, media_type="application/json", headers={"Cache-Control": "no-store"})

    @router.get("/fixed/trades.csv")
    async def fixed_trades_csv(_=Depends(require_token)):
        payload, err = await fetch_trades()
        if err:
            return JSONResponse({"error": err}, status_code=502)
        return Response(trades_csv(payload), media_type="text/csv; charset=utf-8", headers={
            "Content-Disposition": "attachment; filename=nifty_bnf_fixed_points_trades.csv",
            "Cache-Control": "no-store"})

    @router.get("/fixed/backtest.csv")
    async def fixed_backtest(_=Depends(require_token)):
        if not enabled():
            return JSONResponse({"error": "FIXED_POINTS_URL not set"}, status_code=503)
        try:
            r = await _get("/backtest.csv", timeout=httpx.Timeout(20.0, connect=5.0))
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"not reachable: {type(exc).__name__}"}, status_code=502)
        if r.status_code == 404:
            return JSONResponse({"error": "no backtest yet"}, status_code=404)
        if r.status_code != 200:
            return JSONResponse({"error": f"HTTP {r.status_code}"}, status_code=502)
        return Response(r.content, media_type="text/csv; charset=utf-8", headers={
            "Content-Disposition": r.headers.get("content-disposition",
                                                 "attachment; filename=fixed_points_backtest.csv"),
            "Cache-Control": "no-store"})

    async def _control(request: Request, path: str) -> JSONResponse:
        if not cfg.FIXED_POINTS_CONTROLS:
            return JSONResponse({"error": "controls are off on the combined dashboard "
                                          "(set FIXED_POINTS_CONTROLS=true on the BB web service)"},
                                status_code=403)
        if request.headers.get("x-requested-with") != "bb-dashboard":     # blocks cross-site form posts
            return JSONResponse({"error": "bad request"}, status_code=400)
        on = request.query_params.get("on")          # only forward what the bot reads, never ?token=
        qs = f"?on={'1' if on in ('1', 'true', 'yes') else '0'}" if on is not None else ""
        try:
            async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT) as client:
                r = await client.post(cfg.FIXED_POINTS_URL + path + qs,
                                      headers=_headers({"X-Requested-With": "bb-dashboard"}))
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"fixed points bot not reachable: {type(exc).__name__}"},
                                status_code=502)
        _state_cache["data"] = None        # show the new paused state on the next poll
        try:
            body = r.json()
        except ValueError:
            body = {"error": f"HTTP {r.status_code}"}
        logger.info("[Fixed] %s%s -> %s", path, qs, r.status_code)
        # 401 from the bot means FIXED_POINTS_TOKEN is wrong; report it without
        # passing the 401 on (the page would just reload)
        code = 502 if r.status_code == 401 else r.status_code
        if r.status_code == 401:
            body = {"error": "fixed points bot refused FIXED_POINTS_TOKEN"}
        return JSONResponse(body, status_code=code)

    @router.post("/fixed/api/pause")
    async def fixed_pause(request: Request, _=Depends(require_token)):
        return await _control(request, "/api/pause")

    @router.post("/fixed/api/squareoff")
    async def fixed_squareoff(request: Request, _=Depends(require_token)):
        return await _control(request, "/api/squareoff")

    return router
