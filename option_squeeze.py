"""
Option Squeeze tab of this dashboard: the hourly option-squeeze scanner.

That bot (repo ATM-Average-Price-Cross-Strategy-Index-, Railway project
"Index options ATM Squeeze") runs in its own Railway project and serves its
own page. This module shows the same page at /squeeze on THIS dashboard, so
it sits behind the same link as the BB scanner and the fixed points bot:

  GET  /squeeze                      the squeeze bot's page, re-pointed at /squeeze/*
  GET  /squeeze/api/state            its live JSON (polled every 10 s by that page)
  GET  /squeeze/trades.csv           its paper trades
  GET  /squeeze/backtest.csv         its last backtest
  POST /squeeze/api/pause            only when OPTION_SQUEEZE_CONTROLS=true
  POST /squeeze/api/backtest/run     only when OPTION_SQUEEZE_CONTROLS=true
  POST /squeeze/api/backtest/stop    only when OPTION_SQUEEZE_CONTROLS=true

Everything is fetched server-to-server. Nothing on the squeeze bot changes:
if this tab breaks, that bot keeps scanning and its own link keeps working.
"""
import html as _html
import logging
import re
import time
from typing import Optional

import httpx
import jinja2
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from config import cfg

logger = logging.getLogger(__name__)

UPSTREAM_TIMEOUT = httpx.Timeout(8.0, connect=5.0)
STATE_CACHE_SECONDS = 3.0
_state_cache: dict = {"at": 0.0, "data": None}
TITLE = "Option Squeeze · Combined dashboard"
# the squeeze bot rejects POSTs without this header (blocks cross-site form posts)
UPSTREAM_XRW = "optsq-dashboard"
CONTROL_PATHS = ("/api/pause", "/api/backtest/run", "/api/backtest/stop")


def enabled() -> bool:
    return bool(cfg.OPTION_SQUEEZE_URL)


def _headers(extra: Optional[dict] = None) -> dict:
    h = {"User-Agent": "bb-combined-dashboard"}
    if extra:
        h.update(extra)
    return h


async def _get(path: str, timeout=UPSTREAM_TIMEOUT) -> httpx.Response:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        return await client.get(cfg.OPTION_SQUEEZE_URL + path, headers=_headers())


_tabs_env = jinja2.Environment(loader=jinja2.FileSystemLoader("templates"), autoescape=True)


async def fetch_state():
    """(state dict, None) or (None, error text). Cached for a few seconds."""
    if not enabled():
        return None, "OPTION_SQUEEZE_URL not set"
    now = time.monotonic()
    if _state_cache["data"] is not None and now - _state_cache["at"] <= STATE_CACHE_SECONDS:
        return _state_cache["data"], None
    try:
        r = await _get("/api/state")
    except httpx.HTTPError as exc:
        return None, f"option squeeze bot not reachable: {type(exc).__name__}"
    if r.status_code != 200:
        return None, f"option squeeze bot answered HTTP {r.status_code}"
    try:
        data = r.json()
    except ValueError:
        return None, "option squeeze bot sent invalid JSON"
    _state_cache.update(at=now, data=data)
    return data, None


async def feed_status() -> dict:
    """Dhan login of the squeeze bot, for the feed pill on its tab."""
    data, err = await fetch_state()
    if err:
        return {"broker": "Dhan", "state": "down", "text": "Dhan · bot not reachable", "detail": err}
    login = data.get("login") or {}
    sc = data.get("scanner") or {}
    last = sc.get("last_scan") or {}
    mode = (data.get("mode") or "paper").upper()
    if login.get("ok"):
        bits = [f"login {login['at']}" if login.get("at") else "", mode,
                f"last scan {last['time']}" if last.get("time") else "no scan yet today",
                "paused" if sc.get("paused") else ""]
        return {"broker": "Dhan", "state": "ok", "text": "Dhan · connected",
                "detail": " · ".join(b for b in bits if b)}
    if not login:
        return {"broker": "Dhan", "state": "idle", "text": "Dhan · logging in", "detail": mode}
    return {"broker": "Dhan", "state": "down", "text": "Dhan · not connected",
            "detail": " · ".join(b for b in (mode, login.get("error") or "") if b)}


def nav_html(token: Optional[str], active: str = "squeeze") -> str:
    """The same coloured tab bar as every other page (templates/_tabs.html)."""
    return _tabs_env.get_template("_tabs.html").render(
        tab=active, token=token or "", fixed_points_on=bool(cfg.FIXED_POINTS_URL),
        option_squeeze_on=enabled())


def rewrite_page(raw: str, token: Optional[str], controls: bool = False) -> str:
    """Point the squeeze bot's page at /squeeze/* and add the tab bar."""
    page = raw
    for q in ('"', "'"):
        page = page.replace(q + "/api/", q + "/squeeze/api/")
        page = page.replace(q + "/trades.csv", q + "/squeeze/trades.csv")
        page = page.replace(q + "/backtest.csv", q + "/squeeze/backtest.csv")
    page = re.sub(r"<title>.*?</title>", f"<title>{TITLE}</title>", page, count=1, flags=re.S)
    # The tab bar uses the BB pages' colour names; give it values on this page,
    # and a little room since this page has no body padding of its own.
    style = ("<style>.sq-nav{padding:12px 16px 0;max-width:1280px;margin:0 auto}"
             ".sq-nav{--rule:#2b3540;--muted:#8593a1;--faint:#5c6875}"
             ".sq-nav .tabbar{margin:0 0 0}main a{color:var(--acc)}")
    if not controls:
        # view-only here: hide Pause / Run backtest / Stop (their POSTs are refused anyway)
        style += "#pause,button[onclick^=\"post(\"]{display:none!important}"
    style += "</style>"
    page = page.replace("</head>", style + "</head>", 1)
    page = re.sub(r"<body([^>]*)>",
                  lambda m: f'<body{m.group(1)}>\n<div class="sq-nav">{nav_html(token)}</div>',
                  page, count=1)
    return page


def _error_page(title: str, detail: str, token: Optional[str], code: int = 502) -> HTMLResponse:
    body = (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>{TITLE}</title><style>"
        ":root{--ink:#11151b;--panel:#171d25;--panel-2:#1d242e;--rule:#2b3540;--text:#e4e8ec;"
        "--muted:#8593a1;--faint:#5c6875;--hold:#e0a53c;--cool:#6aa8ff}"
        "*{box-sizing:border-box;margin:0;padding:0}body{background:var(--ink);color:var(--text);"
        "font:13px/1.6 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;padding:18px 16px 60px;"
        "max-width:1180px;margin:0 auto}a{color:inherit}"
        ".banner{border:1px solid color-mix(in srgb,var(--hold) 45%,transparent);"
        "background:color-mix(in srgb,var(--hold) 8%,transparent);color:var(--hold);border-radius:3px;"
        "padding:12px 14px;overflow-wrap:anywhere}.banner p{color:var(--muted);margin-top:6px}"
        "code{color:var(--text)}</style></head><body>"
        f"{nav_html(token)}<div class=banner><b>{_html.escape(title)}</b><p>{detail}</p></div>"
        "</body></html>")
    return HTMLResponse(body, status_code=code, headers={"Cache-Control": "no-store"})


async def _passthrough_csv(path: str, filename: str) -> Response:
    if not enabled():
        return JSONResponse({"error": "OPTION_SQUEEZE_URL not set"}, status_code=503)
    try:
        r = await _get(path, timeout=httpx.Timeout(20.0, connect=5.0))
    except httpx.HTTPError as exc:
        return JSONResponse({"error": f"not reachable: {type(exc).__name__}"}, status_code=502)
    if r.status_code == 404:
        return JSONResponse({"error": "nothing stored yet"}, status_code=404)
    if r.status_code != 200:
        return JSONResponse({"error": f"HTTP {r.status_code}"}, status_code=502)
    return Response(r.content, media_type="text/csv; charset=utf-8", headers={
        "Content-Disposition": r.headers.get("content-disposition", f"attachment; filename={filename}"),
        "Cache-Control": "no-store"})


def build_router(require_token) -> APIRouter:
    router = APIRouter()

    @router.get("/squeeze")
    async def squeeze_page(token: Optional[str] = Query(default=None), _=Depends(require_token)):
        if not enabled():
            return _error_page("Option Squeeze tab is off",
                               "Set <code>OPTION_SQUEEZE_URL</code> on this service to the option squeeze "
                               "bot's Railway URL.", token, 503)
        try:
            r = await _get("/")
        except httpx.HTTPError as exc:
            logger.warning("[Squeeze] page fetch failed: %s", exc)
            return _error_page("Option squeeze bot not reachable",
                               f"Could not reach <code>{_html.escape(cfg.OPTION_SQUEEZE_URL)}</code> "
                               f"({_html.escape(type(exc).__name__)}). The bot itself may be "
                               "redeploying - this page will work again once it is up.", token)
        if r.status_code != 200 or "text/html" not in r.headers.get("content-type", ""):
            return _error_page("Option squeeze bot returned an error",
                               f"HTTP {r.status_code} from <code>/</code>. Check that bot's deploy logs.", token)
        page = HTMLResponse(rewrite_page(r.text, token, cfg.OPTION_SQUEEZE_CONTROLS),
                            headers={"Cache-Control": "no-store"})
        if cfg.DASHBOARD_TOKEN and token == cfg.DASHBOARD_TOKEN:
            # that page's JSON polls carry no ?token=; they need the cookie
            page.set_cookie("dash_token", token, httponly=True, samesite="lax", max_age=86400)
        return page

    @router.get("/squeeze/api/state")
    async def squeeze_state(_=Depends(require_token)):
        if not enabled():
            return JSONResponse({"error": "OPTION_SQUEEZE_URL not set"}, status_code=503)
        data, err = await fetch_state()
        if err:
            return JSONResponse({"error": err}, status_code=502)
        out = dict(data)
        out["readonly"] = bool(data.get("readonly")) or not cfg.OPTION_SQUEEZE_CONTROLS
        return JSONResponse(out, headers={"Cache-Control": "no-store"})

    @router.get("/squeeze/trades.csv")
    async def squeeze_trades_csv(_=Depends(require_token)):
        return await _passthrough_csv("/trades.csv", "option_squeeze_trades.csv")

    @router.get("/squeeze/backtest.csv")
    async def squeeze_backtest_csv(_=Depends(require_token)):
        return await _passthrough_csv("/backtest.csv", "option_squeeze_backtest.csv")

    async def _control(request: Request, path: str) -> JSONResponse:
        if not cfg.OPTION_SQUEEZE_CONTROLS:
            return JSONResponse({"error": "controls are off on the combined dashboard "
                                          "(set OPTION_SQUEEZE_CONTROLS=true on the BB web service)"},
                                status_code=403)
        if request.headers.get("x-requested-with") != UPSTREAM_XRW:      # blocks cross-site form posts
            return JSONResponse({"error": "bad request"}, status_code=400)
        on = request.query_params.get("on")          # only forward what the bot reads, never ?token=
        qs = f"?on={'1' if on in ('1', 'true', 'yes') else '0'}" if (on is not None and path == "/api/pause") else ""
        try:
            async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT) as client:
                r = await client.post(cfg.OPTION_SQUEEZE_URL + path + qs,
                                      headers=_headers({"X-Requested-With": UPSTREAM_XRW}))
        except httpx.HTTPError as exc:
            return JSONResponse({"error": f"option squeeze bot not reachable: {type(exc).__name__}"},
                                status_code=502)
        _state_cache["data"] = None
        try:
            body = r.json()
        except ValueError:
            body = {"error": f"HTTP {r.status_code}"}
        logger.info("[Squeeze] %s%s -> %s", path, qs, r.status_code)
        return JSONResponse(body, status_code=r.status_code)

    @router.post("/squeeze/api/pause")
    async def squeeze_pause(request: Request, _=Depends(require_token)):
        return await _control(request, "/api/pause")

    @router.post("/squeeze/api/backtest/run")
    async def squeeze_backtest_run(request: Request, _=Depends(require_token)):
        return await _control(request, "/api/backtest/run")

    @router.post("/squeeze/api/backtest/stop")
    async def squeeze_backtest_stop(request: Request, _=Depends(require_token)):
        return await _control(request, "/api/backtest/stop")

    return router
