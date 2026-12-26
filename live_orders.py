"""
Real Zerodha orders for the paper signals (25 Dec 2026, user decision).

The paper engine stays the single source of truth for WHEN to enter and exit;
this module mirrors those moments with real option orders:

  entry   paper signal created (One Hour track, option not blocked)
          -> BUY LIMIT just above the ask; re-priced, then cancelled if unfilled
  stop    once the buy fills -> SELL SL (stop-limit) at the paper premium stop,
          kept in step with the paper stop (break-even after T1, T1 after T2,
          Supertrend trail); re-placed each morning while the trade is carried
  exit    paper trade closes (stop, T3, Supertrend flip, 15:20 same-day close,
          max hold) -> cancel the SL, SELL LIMIT just below the bid, re-priced
          until filled

With LIVE_LOTS=1 a lot cannot be split, so the paper T1/T2 part-exits are not
mirrored: the whole lot is held and protected by the moving stop until the
paper trade's final exit.

Guards: dashboard Live/Shadow toggle (+ LIVE_TRADING master switch), kill
switch (closes every live position), daily loss limit
(LIVE_DAILY_LOSS_LIMIT, realised + open), LIVE_MAX_OPEN, funds check, market
hours. Orders go through KITE_ORDER_PROXY (the registered static IP).

Manual check:  python live_orders.py --test-order [SYMBOL]
  places one BUY LIMIT far below the market for the nearest ATM CE of SYMBOL
  (default NIFTY 50), then cancels it - proves the static IP route works.
"""
import asyncio
import logging
import math
import sys
from datetime import date, datetime, time as dtime
from typing import Dict, Optional

from clock import now_naive
from config import cfg, ONE_HOUR_TF
from database import LiveOrder, session_scope

logger = logging.getLogger(__name__)

TERMINAL = {"COMPLETE", "CANCELLED", "REJECTED"}


def round_tick(px: float, tick: float, up: bool) -> float:
    tick = tick or 0.05
    n = px / tick
    n = math.ceil(n - 1e-9) if up else math.floor(n + 1e-9)
    return round(max(tick, n * tick), 2)


def track_of(signal: Dict) -> str:
    return "1h" if signal.get("timeframe") == ONE_HOUR_TF else "15m"


class LiveTrader:
    def __init__(self, feed=None, notifier=None):
        self.feed = feed
        self.notifier = notifier
        self._client = None
        self._client_token = None
        self._pos: Dict[int, Dict] = {}          # signal_id -> live state
        self._loaded = False
        self._lock = asyncio.Lock()
        self._loss_alerted: Optional[date] = None
        self.route_bad: Optional[date] = None      # route check failed today
        self.route_ok: Optional[date] = None       # route check passed today

    # ---------------------------------------------------------------- setup
    @staticmethod
    def enabled() -> bool:
        """New live entries: master switch on AND dashboard set to Live."""
        if not cfg.LIVE_TRADING:
            return False
        import livestate
        return livestate.trading_mode() == "live"

    def has_open(self) -> bool:
        return any(p.get("state") in ("PENDING", "OPEN", "EXITING") for p in self._pos.values())

    @staticmethod
    def tracks():
        return {t.strip() for t in (cfg.LIVE_TRACKS or "").split(",") if t.strip()}

    def client(self):
        """KiteConnect for ORDER calls, routed through the static-IP proxy."""
        kite = getattr(self.feed, "kite", None)
        token = getattr(kite, "access_token", None) if kite else None
        if not token:
            raise RuntimeError("Kite not signed in")
        if self._client is None or self._client_token != token:
            from kiteconnect import KiteConnect
            proxies = ({"http": cfg.KITE_ORDER_PROXY, "https": cfg.KITE_ORDER_PROXY}
                       if cfg.KITE_ORDER_PROXY else None)
            c = KiteConnect(api_key=cfg.KITE_API_KEY, proxies=proxies, timeout=10)
            c.set_access_token(token)
            self._client, self._client_token = c, token
        return self._client

    async def _k(self, fn, label: str):
        """One broker call off the event loop. Orders are never retried blindly."""
        return await asyncio.to_thread(fn)

    def contract(self, token: int) -> Optional[Dict]:
        for exchange in ("NFO", "BFO"):
            for row in getattr(self.feed, "_instruments", {}).get(exchange, []):
                if int(row.get("instrument_token") or 0) == int(token):
                    return {"exchange": exchange, "tradingsymbol": row["tradingsymbol"],
                            "lot_size": int(row.get("lot_size") or 1),
                            "tick": float(row.get("tick_size") or 0.05)}
        return None

    async def _say(self, text: str) -> None:
        logger.info("[Live] %s", text)
        if self.notifier:
            try:
                await self.notifier.send("LIVE: " + text)
            except Exception:
                pass

    # ---------------------------------------------------------------- state
    def _record(self, **kw) -> int:
        with session_scope() as db:
            row = LiveOrder(trade_date=now_naive().date(), updated_at=now_naive(), **kw)
            db.add(row)
            db.flush()
            return row.id

    @staticmethod
    def _update(row_id: int, **kw) -> None:
        with session_scope() as db:
            row = db.get(LiveOrder, row_id)
            if row:
                for k, v in kw.items():
                    setattr(row, k, v)
                row.updated_at = now_naive()

    def _load(self) -> None:
        """Rebuild open live positions from live_orders after a restart."""
        if self._loaded:
            return
        self._loaded = True
        with session_scope() as db:
            rows = db.query(LiveOrder).filter(LiveOrder.leg.in_(["ENTRY", "SL", "EXIT"])) \
                     .order_by(LiveOrder.id).all()
            by_sig: Dict[int, list] = {}
            for r in rows:
                by_sig.setdefault(r.signal_id, []).append(r)
        for sid, legs in by_sig.items():
            entry = next((r for r in legs if r.leg == "ENTRY" and (r.filled_qty or 0) > 0), None)
            if not entry:
                continue
            sold = sum((r.filled_qty or 0) for r in legs if r.side == "SELL")
            if sold >= (entry.filled_qty or 0):
                continue
            sl = [r for r in legs if r.leg == "SL" and r.status not in TERMINAL]
            self._pos[sid] = {"sid": sid, "state": "OPEN", "exchange": entry.exchange,
                              "tradingsymbol": entry.tradingsymbol, "qty": entry.filled_qty - sold,
                              "buy_avg": entry.avg_price,
                              "sl_row": sl[-1].id if sl else None,
                              "sl_oid": sl[-1].order_id if sl else None,
                              "sl_trigger": sl[-1].trigger_price if sl else None,
                              "sl_date": sl[-1].trade_date if sl else None}
        if self._pos:
            logger.info("[Live] %d open live position(s) restored", len(self._pos))

    # ---------------------------------------------------------------- guards
    def day_pnl(self, marks: Dict[int, float] = None) -> float:
        """
        Today's live P&L: every sell filled today against its own buy price,
        plus open positions at `marks` (bid) against their buy price. A trade
        carried in from an earlier day counts in full on the day it closes.
        """
        today = now_naive().date()
        with session_scope() as db:
            sells = db.query(LiveOrder).filter(LiveOrder.trade_date == today,
                                               LiveOrder.side == "SELL",
                                               LiveOrder.leg != "TEST",
                                               LiveOrder.filled_qty > 0).all()
            sids = {r.signal_id for r in sells}
            buys = {r.signal_id: r.avg_price for r in db.query(LiveOrder).filter(
                LiveOrder.leg == "ENTRY", LiveOrder.signal_id.in_(sids or {-1}),
                LiveOrder.filled_qty > 0).all()}
            pnl = sum(((r.avg_price or 0) - (buys.get(r.signal_id) or r.avg_price or 0)) * r.filled_qty
                      for r in sells)
        for sid, p in self._pos.items():
            if p.get("state") in ("OPEN", "EXITING") and p.get("buy_avg"):
                mark = (marks or {}).get(sid) or p.get("mark") or p["buy_avg"]
                pnl += (float(mark) - float(p["buy_avg"])) * p["qty"]
        return round(pnl, 2)

    def loss_hit(self, marks: Dict[int, float] = None) -> bool:
        return self.day_pnl(marks) <= -abs(cfg.LIVE_DAILY_LOSS_LIMIT)

    # ---------------------------------------------------------------- entry
    async def on_signal(self, sig: Dict) -> None:
        if not self.enabled() or track_of(sig) not in self.tracks():
            return
        try:
            if self.route_ok != now_naive().date() and self.route_bad != now_naive().date():
                await self.route_check()        # switched to Live after 08:45
            async with self._lock:
                self._load()
                await self._enter(sig)
        except Exception as exc:
            logger.exception("[Live] entry for #%s failed", sig.get("id"))
            await self._say(f"{sig.get('symbol')} entry ERROR: {exc}")

    async def _enter(self, sig: Dict) -> None:
        import livestate
        sid, sym = sig["id"], sig["symbol"]
        why = None
        now = now_naive()
        if sig.get("option_blocked") or not sig.get("opt_entry") or not sig.get("opt_token"):
            why = f"no tradable option ({sig.get('option_block_reason') or 'no premium'})"
        elif livestate.kill_switch_on():
            why = "kill switch on"
        elif self.route_bad == now.date():
            why = "order route failed this morning's check (proxy / static IP)"
        elif not (dtime(9, 15) <= now.time() <= dtime(15, 20)):
            why = "outside market hours"
        elif sum(1 for p in self._pos.values() if p.get("state") in ("PENDING", "OPEN")) >= cfg.LIVE_MAX_OPEN:
            why = f"{cfg.LIVE_MAX_OPEN} live positions already open"
        elif self.loss_hit():
            why = f"daily loss limit ₹{cfg.LIVE_DAILY_LOSS_LIMIT:,.0f} reached"
        if why:
            await self._say(f"{sym} {sig.get('option_hint')} NOT traded - {why}")
            return
        c = self.contract(sig["opt_token"])
        if not c:
            await self._say(f"{sym} NOT traded - option contract {sig['opt_token']} not found")
            return
        qty = c["lot_size"] * max(1, cfg.LIVE_LOTS)
        # Liquidity, read from the live order book right before the buy
        # (user 26 Dec 2026). Live orders only - the paper trade is unchanged.
        try:
            bk = await self.book(c["exchange"], c["tradingsymbol"])
        except Exception as exc:
            await self._say(f"{sym} {sig.get('option_hint')} NOT traded - order book unreadable ({exc})")
            return
        skip = None
        if bk["bid"] <= 0 or bk["ask"] <= 0:
            skip = f"no {'bid' if bk['bid'] <= 0 else 'ask'} in the order book"
        elif (bk["ask"] - bk["bid"]) / bk["ask"] * 100 > cfg.LIVE_MAX_SPREAD_PCT:
            skip = (f"spread ₹{bk['bid']}/₹{bk['ask']} is "
                    f"{(bk['ask'] - bk['bid']) / bk['ask'] * 100:.1f}% of the premium "
                    f"(max {cfg.LIVE_MAX_SPREAD_PCT:g}%)")
        elif bk["ask_qty"] < qty:
            skip = f"only {bk['ask_qty']} on offer at ₹{bk['ask']}, need {qty} (1 lot)"
        elif bk["oi"] <= 0:
            skip = "open interest missing"
        elif bk["oi"] < cfg.MIN_OPTION_OI:
            skip = f"OI {bk['oi']:,.0f} below {cfg.MIN_OPTION_OI:,.0f}"
        if skip:
            await self._say(f"{sym} {c['tradingsymbol']} NOT traded - {skip} (paper trade continues)")
            return
        price = round_tick(bk["ask"] * (1 + cfg.LIVE_ENTRY_BUFFER_PCT / 100), c["tick"], up=True)
        # Funds (not an order endpoint - any IP).
        avail = await self.funds()
        if avail is None:
            await self._say(f"{sym}: could not read your Zerodha funds - placing the order anyway "
                            f"(Zerodha rejects it if funds are short)")
        elif avail < price * qty * 1.02:
            await self._say(f"{sym} {sig.get('option_hint')} NOT traded - funds ₹{avail:,.0f} < "
                            f"₹{price * qty * 1.02:,.0f} needed for {qty} @ ₹{price}")
            return
        row = self._record(signal_id=sid, leg="ENTRY", side="BUY", exchange=c["exchange"],
                           tradingsymbol=c["tradingsymbol"], qty=qty, order_type="LIMIT",
                           price=price, status="PLACING")
        try:
            oid = await self._k(lambda: self.client().place_order(
                variety="regular", exchange=c["exchange"], tradingsymbol=c["tradingsymbol"],
                transaction_type="BUY", quantity=qty, product=cfg.LIVE_PRODUCT,
                order_type="LIMIT", price=price, validity="DAY", tag=cfg.LIVE_ORDER_TAG), "buy")
        except Exception as exc:
            self._update(row, status="ERROR", message=str(exc)[:300])
            await self._say(f"{sym} BUY {c['tradingsymbol']} FAILED: {exc}")
            return
        self._update(row, order_id=str(oid), status="PLACED")
        self._pos[sid] = {"sid": sid, "state": "PENDING", "exchange": c["exchange"],
                          "tradingsymbol": c["tradingsymbol"], "tick": c["tick"], "qty": qty,
                          "entry_row": row, "entry_oid": str(oid), "entry_date": now.date(),
                          "opt_sl": float(sig["opt_sl"]) if sig.get("opt_sl") else None,
                          "sl_trigger": None}
        await self._say(f"{sym} BUY {qty} {c['tradingsymbol']} limit ₹{price} placed (order {oid})")
        asyncio.create_task(self._watch_entry(sid, sig))

    async def funds(self) -> Optional[float]:
        """Available equity funds at Zerodha (Kite 'available' / live balance)."""
        try:
            m = await self._k(lambda: self.feed.kite.margins("equity"), "margins")
            av = (m or {}).get("available") or {}
            v = av.get("live_balance")
            if v is None:
                v = av.get("cash")
            return float(v) if v is not None else None
        except Exception as exc:
            logger.warning("[Live] funds read failed: %s", exc)
            return None

    async def _order(self, oid: str) -> Dict:
        hist = await self._k(lambda: self.client().order_history(oid), "history")
        return hist[-1] if hist else {}

    async def _watch_entry(self, sid: int, sig: Dict) -> None:
        p = self._pos.get(sid)
        if not p:
            return
        tries = 0
        while True:
            await asyncio.sleep(max(5, cfg.LIVE_ENTRY_WAIT_SEC // 3))
            try:
                o = await self._order(p["entry_oid"])
                p["status_err"] = 0
            except Exception as exc:
                logger.warning("[Live] entry status #%s: %s", sid, exc)
                p["status_err"] = (p.get("status_err") or 0) + 1
                if p["status_err"] == 8:          # ~2 minutes
                    await self._say(f"{sig['symbol']} cannot read the BUY order {p['entry_oid']} from "
                                    f"Zerodha for 2 min ({exc}) - check Kite")
                continue
            st = o.get("status")
            if st == "COMPLETE":
                p.update(state="OPEN", buy_avg=float(o.get("average_price") or 0),
                         qty=int(o.get("filled_quantity") or p["qty"]))
                self._update(p["entry_row"], status="COMPLETE", filled_qty=p["qty"],
                             avg_price=p["buy_avg"])
                await self._say(f"{sig['symbol']} BOUGHT {p['qty']} {p['tradingsymbol']} @ ₹{p['buy_avg']}")
                await self._after_fill(sid)
                return
            if st in ("CANCELLED", "REJECTED"):
                self._update(p["entry_row"], status=st, message=o.get("status_message"))
                filled = int(o.get("filled_quantity") or 0)
                if filled > 0:                              # partial then cancelled
                    p.update(state="OPEN", qty=filled, buy_avg=float(o.get("average_price") or 0))
                    self._update(p["entry_row"], filled_qty=filled, avg_price=p["buy_avg"])
                    await self._say(f"{sig['symbol']} part-filled {filled} {p['tradingsymbol']} @ ₹{p['buy_avg']}")
                    await self._after_fill(sid)
                else:
                    p["state"] = "DONE"
                    await self._say(f"{sig['symbol']} BUY {st}: {o.get('status_message') or ''}")
                return
            tries += 1
            if tries >= 3:          # ~LIVE_ENTRY_WAIT_SEC passed: cancel, don't chase
                try:
                    await self._k(lambda: self.client().cancel_order("regular", p["entry_oid"]), "cancel")
                except Exception as exc:
                    logger.warning("[Live] cancel entry #%s: %s", sid, exc)
                tries = -10         # keep polling until the cancel shows up

    async def _after_fill(self, sid: int) -> None:
        async with self._lock:
            p = self._pos[sid]
            if p.get("paper_closed"):
                await self._exit(sid, p["paper_closed"], bid=p.get("mark"))
            else:
                await self._place_sl(sid, p.get("opt_sl"))

    # ---------------------------------------------------------------- stop
    async def _place_sl(self, sid: int, trigger: Optional[float]) -> None:
        p = self._pos.get(sid)
        if not p or p.get("state") != "OPEN" or not trigger:
            if p and not trigger:
                await self._say(f"#{sid} {p['tradingsymbol']} has NO stop price - watch it")
            return
        tick = p.get("tick") or 0.05
        trig = round_tick(float(trigger), tick, up=False)
        price = round_tick(trig * (1 - cfg.LIVE_SL_BUFFER_PCT / 100), tick, up=False)
        row = self._record(signal_id=sid, leg="SL", side="SELL", exchange=p["exchange"],
                           tradingsymbol=p["tradingsymbol"], qty=p["qty"], order_type="SL",
                           price=price, trigger_price=trig, status="PLACING")
        try:
            oid = await self._k(lambda: self.client().place_order(
                variety="regular", exchange=p["exchange"], tradingsymbol=p["tradingsymbol"],
                transaction_type="SELL", quantity=p["qty"], product=cfg.LIVE_PRODUCT,
                order_type="SL", trigger_price=trig, price=price, validity="DAY",
                tag=cfg.LIVE_ORDER_TAG), "sl")
        except Exception as exc:
            self._update(row, status="ERROR", message=str(exc)[:300])
            await self._sl_failed(sid, trig, f"not accepted: {exc}")
            return
        self._update(row, order_id=str(oid), status="OPEN")
        p.update(sl_row=row, sl_oid=str(oid), sl_trigger=trig, sl_date=now_naive().date())
        # Confirm it is really resting at Zerodha (accepted orders can still be
        # rejected by the RMS / exchange a moment later).
        await asyncio.sleep(2)
        try:
            o = await self._order(str(oid))
        except Exception as exc:
            await self._say(f"#{sid} stop-loss placed (order {oid}) but its status could not be read "
                            f"({exc}) - check it in Kite")
            return
        st = o.get("status") or "?"
        if st in ("REJECTED", "CANCELLED"):
            self._update(row, status=st, message=o.get("status_message"))
            p["sl_oid"] = None
            await self._sl_failed(sid, trig, f"{st} by Zerodha: {o.get('status_message') or ''}")
            return
        p["sl_fail"] = 0
        await self._say(f"#{sid} stop-loss CONFIRMED at Zerodha - SELL {p['qty']} {p['tradingsymbol']} "
                        f"trigger ₹{trig} ({st}, order {oid})")

    async def book(self, exchange: str, tradingsymbol: str) -> Dict:
        """Live order book top for one contract: bid/ask price and quantity, LTP, OI."""
        key = f"{exchange}:{tradingsymbol}"
        q = await self._k(lambda: self.feed.kite.quote([key]), "quote")
        d = (q or {}).get(key) or {}
        dep = d.get("depth") or {}
        b = (dep.get("buy") or [{}])[0] or {}
        a = (dep.get("sell") or [{}])[0] or {}
        f = lambda v: float(v) if v not in (None, "") else 0.0
        return {"bid": f(b.get("price")), "bid_qty": int(f(b.get("quantity"))),
                "ask": f(a.get("price")), "ask_qty": int(f(a.get("quantity"))),
                "ltp": f(d.get("last_price")), "oi": f(d.get("oi"))}

    async def _bid(self, p: Dict) -> Optional[float]:
        try:
            key = f"{p['exchange']}:{p['tradingsymbol']}"
            q = await self._k(lambda: self.feed.kite.quote([key]), "quote")
            d = (q or {}).get(key) or {}
            return ((d.get("depth") or {}).get("buy") or [{}])[0].get("price") or d.get("last_price")
        except Exception:
            return None

    async def _sl_failed(self, sid: int, trig: float, why: str) -> None:
        """
        Stop-loss not resting at Zerodha. Price already at/below the stop ->
        sell now. Otherwise try again up to 3 times, then alert UNPROTECTED.
        """
        p = self._pos[sid]
        p["sl_fail"] = (p.get("sl_fail") or 0) + 1
        bid = await self._bid(p)
        if bid and float(bid) <= trig:
            await self._say(f"#{sid} stop-loss {why} - price ₹{bid} is already at/below the stop "
                            f"₹{trig}: SELLING NOW")
            await self._exit(sid, "stop-loss could not rest - price below stop", bid=bid)
            return
        if p["sl_fail"] < 3:
            await self._say(f"#{sid} stop-loss {why} - retrying ({p['sl_fail']}/3)")
            await asyncio.sleep(3)
            await self._place_sl(sid, trig)
            return
        await self._say(f"#{sid} {p['tradingsymbol']} is UNPROTECTED - stop-loss {why} (3 tries). "
                        f"Place a stop in Kite yourself or press the kill switch.")

    async def _move_sl(self, sid: int, trigger: float) -> None:
        p = self._pos[sid]
        tick = p.get("tick") or 0.05
        trig = round_tick(float(trigger), tick, up=False)
        if p.get("sl_trigger") and trig <= p["sl_trigger"] + tick / 2:
            return                                      # stops only move up
        price = round_tick(trig * (1 - cfg.LIVE_SL_BUFFER_PCT / 100), tick, up=False)
        try:
            await self._k(lambda: self.client().modify_order(
                "regular", p["sl_oid"], quantity=p["qty"], order_type="SL",
                trigger_price=trig, price=price, validity="DAY"), "modify sl")
            self._update(p["sl_row"], trigger_price=trig, price=price)
            p["sl_trigger"] = trig
            logger.info("[Live] #%s stop moved to %.2f", sid, trig)
        except Exception as exc:
            logger.warning("[Live] stop move #%s failed: %s", sid, exc)
            if p.get("sl_move_alert") != trig:
                p["sl_move_alert"] = trig
                await self._say(f"#{sid} could not move the stop-loss to ₹{trig} ({exc}) - "
                                f"it stays at ₹{p.get('sl_trigger')}")

    # ---------------------------------------------------------------- updates
    async def on_update(self, s: Dict) -> None:
        """Called by the paper engine after every step that changed a trade."""
        sid = s.get("id")
        if sid not in self._pos:            # managed even after a switch to Shadow
            return
        try:
            async with self._lock:
                p = self._pos.get(sid)
                if not p:
                    return
                closed = s.get("status") not in ("OPEN", "RUNNING")
                if p["state"] == "PENDING":
                    if closed:          # paper already out before the buy filled
                        p["paper_closed"] = f"paper {s.get('status')} before the buy filled"
                        p["mark"] = s.get("opt_bid_now") or s.get("opt_exit")
                        try:
                            await self._k(lambda: self.client().cancel_order("regular", p["entry_oid"]), "cancel")
                        except Exception:
                            pass        # already filled: the entry watcher sells it
                    else:
                        new = float(s.get("opt_trail_sl") or s.get("opt_sl") or 0)
                        p["opt_sl"] = max(new, p.get("opt_sl") or 0) or None
                    return
                if p["state"] != "OPEN":
                    return
                if closed:
                    await self._exit(sid, f"paper {s.get('status')}" + (f": {s['notes']}" if s.get('notes') else ""),
                                     bid=s.get("opt_bid_now") or s.get("opt_exit"))
                    return
                stop = s.get("opt_trail_sl") or s.get("opt_sl")
                if stop and p.get("sl_oid"):
                    await self._move_sl(sid, float(stop))
                p["mark"] = s.get("opt_bid_now") or s.get("opt_ltp_now")
        except Exception as exc:
            logger.exception("[Live] update #%s failed", sid)
            await self._say(f"#{sid} update ERROR: {exc}")

    async def _exit(self, sid: int, why: str, bid: Optional[float]) -> None:
        p = self._pos[sid]
        # 1) the exchange stop may already have filled
        if p.get("sl_oid"):
            try:
                o = await self._order(p["sl_oid"])
                if o.get("status") == "COMPLETE":
                    self._update(p["sl_row"], status="COMPLETE", filled_qty=int(o.get("filled_quantity") or 0),
                                 avg_price=float(o.get("average_price") or 0))
                    p["state"] = "DONE"
                    await self._say(f"#{sid} {p['tradingsymbol']} stopped out at the exchange "
                                    f"@ ₹{o.get('average_price')}")
                    return
                if o.get("status") not in TERMINAL:
                    await self._k(lambda: self.client().cancel_order("regular", p["sl_oid"]), "cancel sl")
                    self._update(p["sl_row"], status="CANCELLED")
            except Exception as exc:
                logger.warning("[Live] stop check/cancel #%s: %s", sid, exc)
        # 2) sell at the bid, re-priced until filled
        p["state"] = "EXITING"
        asyncio.create_task(self._sell_out(sid, why, bid))

    async def _held_qty(self, p: Dict) -> Optional[int]:
        try:
            net = (await self._k(lambda: self.feed.kite.positions(), "positions") or {}).get("net") or []
            return sum(int(r.get("quantity") or 0) for r in net
                       if r.get("tradingsymbol") == p["tradingsymbol"]
                       and (r.get("product") or cfg.LIVE_PRODUCT) == cfg.LIVE_PRODUCT)
        except Exception:
            return None

    async def _sell_out(self, sid: int, why: str, bid: Optional[float]) -> None:
        """
        Sell the whole position with a limit order until it fills (user 26 Dec
        2026): 0.5% under the best bid, stepping to 1/3/6/10% under it, then
        re-priced at the live bid every 10 s - never below LIVE_EXIT_FLOOR_PCT
        under the last price seen when the exit started. No bid -> alert at
        once and wait for one. Stops if the position is already flat at
        Zerodha (closed by hand) or the session ends.
        """
        p = self._pos[sid]
        tick = p.get("tick") or 0.05
        steps = [cfg.LIVE_EXIT_BUFFER_PCT, cfg.LIVE_EXIT_BUFFER_PCT * 2, 3.0, 6.0, 10.0]
        row = oid = None
        ref = None                       # last price when the exit started -> floor
        n = 0
        no_bid_alerted = slow_alerted = floor_alerted = False
        last_alert = 0.0
        import time as _t
        while True:
            if now_naive().time() > dtime(15, 29, 30):
                await self._say(f"#{sid} {p['tradingsymbol']} EXIT NOT FILLED by the close - "
                                f"position still open, handle it in Kite")
                return
            try:
                bk = await self.book(p["exchange"], p["tradingsymbol"])
            except Exception as exc:
                bk = {"bid": 0.0, "ltp": 0.0}
                logger.warning("[Live] exit book #%s: %s", sid, exc)
            if ref is None:
                ref = bk.get("ltp") or bk.get("bid") or bid or p.get("buy_avg")
            floor = round_tick(float(ref) * (1 - cfg.LIVE_EXIT_FLOOR_PCT / 100), tick, up=True)
            best = bk.get("bid") or 0
            if best <= 0:
                if not no_bid_alerted:
                    no_bid_alerted = True
                    await self._say(f"#{sid} {p['tradingsymbol']}: NO BUYER in the order book - "
                                    f"exit waiting for a bid ({why}). Check Kite.")
                await asyncio.sleep(10)
                if oid and await self._sold(sid, row, oid):
                    return
                continue
            buf = steps[min(n, len(steps) - 1)]
            price = round_tick(best * (1 - buf / 100), tick, up=False)
            if price < floor:
                price = floor
                if not floor_alerted:
                    floor_alerted = True
                    await self._say(f"#{sid} {p['tradingsymbol']}: bid ₹{best} is far below the last "
                                    f"price ₹{ref} - holding the sell at the floor ₹{floor} "
                                    f"({cfg.LIVE_EXIT_FLOOR_PCT:g}% under). Sell in Kite if you want out lower.")
            try:
                if oid is None:
                    held = await self._held_qty(p)
                    if held is not None and held <= 0:
                        p["state"] = "DONE"
                        await self._say(f"#{sid} {p['tradingsymbol']} already flat at Zerodha "
                                        f"(closed outside the bot) - nothing to sell")
                        return
                    row = self._record(signal_id=sid, leg="EXIT", side="SELL", exchange=p["exchange"],
                                       tradingsymbol=p["tradingsymbol"], qty=p["qty"], order_type="LIMIT",
                                       price=price, status="PLACING", message=why[:200])
                    oid = str(await self._k(lambda: self.client().place_order(
                        variety="regular", exchange=p["exchange"], tradingsymbol=p["tradingsymbol"],
                        transaction_type="SELL", quantity=p["qty"], product=cfg.LIVE_PRODUCT,
                        order_type="LIMIT", price=price, validity="DAY", tag=cfg.LIVE_ORDER_TAG), "sell"))
                    self._update(row, order_id=oid, status="OPEN")
                    await self._say(f"#{sid} SELL {p['qty']} {p['tradingsymbol']} limit ₹{price} ({why})")
                else:
                    await self._k(lambda: self.client().modify_order(
                        "regular", oid, quantity=p["qty"], order_type="LIMIT", price=price), "modify sell")
                    self._update(row, price=price)
            except Exception as exc:
                logger.warning("[Live] sell #%s attempt %d: %s", sid, n + 1, exc)
                if oid is None and row:
                    self._update(row, status="ERROR", message=str(exc)[:300])
                    row = None
            n += 1
            await asyncio.sleep(10)
            if oid:
                if await self._sold(sid, row, oid):
                    return
                try:
                    st = (await self._order(oid)).get("status")
                except Exception:
                    st = None
                if st in ("CANCELLED", "REJECTED"):
                    o = await self._order(oid)
                    self._update(row, status=st, message=o.get("status_message"))
                    await self._say(f"#{sid} exit order {st}: {o.get('status_message') or ''} - placing a new one")
                    row = oid = None
            if n == len(steps) and not slow_alerted:
                slow_alerted = True
                last_alert = _t.monotonic()
                await self._say(f"#{sid} {p['tradingsymbol']} exit NOT FILLED after {n} tries "
                                f"(bid ₹{best}) - still trying every 10 s. You can sell in Kite yourself.")
            elif slow_alerted and _t.monotonic() - last_alert > 300:
                last_alert = _t.monotonic()
                await self._say(f"#{sid} {p['tradingsymbol']} exit still NOT FILLED - still trying")

    async def _sold(self, sid: int, row, oid: str) -> bool:
        p = self._pos[sid]
        try:
            o = await self._order(oid)
        except Exception as exc:
            logger.warning("[Live] sell status #%s: %s", sid, exc)
            return False
        if o.get("status") != "COMPLETE":
            return False
        avg = float(o.get("average_price") or 0)
        self._update(row, status="COMPLETE", filled_qty=p["qty"], avg_price=avg)
        p["state"] = "DONE"
        pnl = (avg - float(p.get("buy_avg") or avg)) * p["qty"]
        await self._say(f"#{sid} SOLD {p['qty']} {p['tradingsymbol']} @ ₹{avg} | "
                        f"P&L ₹{pnl:+,.0f} | today ₹{self.day_pnl():+,.0f}")
        return True

    # ---------------------------------------------------------------- each cycle
    async def reconcile(self) -> None:
        """Every manage cycle: exchange stop fills, morning stop re-placement,
        unfilled exits, daily loss alert. Runs in Shadow too while a live
        position is still open."""
        async with self._lock:
            self._load()
            if not self.has_open():
                return
            today = now_naive().date()
            for sid, p in list(self._pos.items()):
                if p.get("state") != "OPEN":
                    continue
                if p.get("sl_oid"):
                    try:
                        o = await self._order(p["sl_oid"])
                    except Exception as exc:
                        logger.warning("[Live] stop status #%s: %s", sid, exc)
                        continue
                    st = o.get("status")
                    if st == "COMPLETE":
                        avg = float(o.get("average_price") or 0)
                        self._update(p["sl_row"], status="COMPLETE", filled_qty=p["qty"], avg_price=avg)
                        p["state"] = "DONE"
                        await self._say(f"#{sid} {p['tradingsymbol']} stopped out at the exchange @ ₹{avg}")
                        continue
                    if st in ("CANCELLED", "REJECTED"):
                        self._update(p["sl_row"], status=st, message=o.get("status_message"))
                        p["sl_oid"] = None
                        await self._sl_failed(sid, p.get("sl_trigger") or p.get("opt_sl") or 0,
                                              f"{st} at Zerodha: {o.get('status_message') or ''}")
                        continue
                    if p.get("sl_date") != today:
                        # DAY order from an earlier session: place a fresh one
                        try:
                            await self._k(lambda: self.client().cancel_order("regular", p["sl_oid"]), "cancel")
                        except Exception:
                            pass
                        p["sl_oid"] = None
                if (p.get("sl_fail") or 0) >= 3:
                    import time as _t
                    if _t.monotonic() < p.get("sl_retry_at", 0):
                        continue                    # unprotected: retry every 5 min, not every cycle
                    p["sl_retry_at"] = _t.monotonic() + 300
                    p["sl_fail"] = 2                # one more try (then alert again)
                if not p.get("sl_oid") and dtime(9, 15) <= now_naive().time() <= dtime(15, 29):
                    await self._place_sl(sid, p.get("sl_trigger") or p.get("opt_sl"))
            await self._check_positions()
            marks = {sid: p.get("mark") for sid, p in self._pos.items()}
            if self.loss_hit(marks) and self._loss_alerted != today:
                self._loss_alerted = today
                await self._say(f"daily loss limit ₹{cfg.LIVE_DAILY_LOSS_LIMIT:,.0f} reached "
                                f"(today ₹{self.day_pnl(marks):+,.0f}) - no new live trades today")

    async def _check_positions(self) -> None:
        """
        Every ~5 min: does Zerodha hold what the bot thinks it holds? Compares
        the net quantity of each live contract (positions API, any IP) and
        alerts once per mismatch.
        """
        import time as _t
        if _t.monotonic() - getattr(self, "_pos_checked", -1e9) < 300:
            return
        self._pos_checked = _t.monotonic()
        want: Dict[str, int] = {}
        for p in self._pos.values():
            if p.get("state") in ("OPEN", "EXITING"):
                want[p["tradingsymbol"]] = want.get(p["tradingsymbol"], 0) + int(p["qty"])
        if not want:
            return
        try:
            net = (await self._k(lambda: self.feed.kite.positions(), "positions") or {}).get("net") or []
        except Exception as exc:
            logger.warning("[Live] positions check failed: %s", exc)
            return
        have = {r.get("tradingsymbol"): int(r.get("quantity") or 0) for r in net}
        seen = getattr(self, "_pos_alerts", set())
        for sym, q in want.items():
            got = have.get(sym, 0)
            key = (sym, q, got)
            if got != q and key not in seen:
                seen.add(key)
                await self._say(f"POSITION MISMATCH {sym}: bot expects {q}, Zerodha shows {got} - check Kite")
        self._pos_alerts = seen

    async def close_all(self, why: str = "Kill switch") -> int:
        """Kill switch: cancel pending buys and sell every live position now."""
        n = 0
        async with self._lock:
            self._load()
            for sid, p in list(self._pos.items()):
                if p.get("state") == "PENDING":
                    p["paper_closed"] = why          # if the buy fills, sell at once
                    try:
                        await self._k(lambda: self.client().cancel_order("regular", p["entry_oid"]), "cancel")
                    except Exception:
                        pass
                    n += 1
                elif p.get("state") == "OPEN":
                    await self._exit(sid, why, bid=p.get("mark"))
                    n += 1
        if n:
            await self._say(f"KILL SWITCH - closing {n} live position(s)")
        return n

    async def _funds_line(self) -> str:
        f = await self.funds()
        if f is None:
            return " | funds: could not read"
        warn = " - LOW, top up before signals" if f < cfg.LIVE_MIN_FUNDS else ""
        return f" | available funds ₹{f:,.0f}{warn}"

    # ---------------------------------------------------------------- route check
    async def route_check(self, symbol: str = "NIFTY 50") -> bool:
        """
        08:45 before the open: send one order that cannot trade (BUY 1 lot of
        the nearest NIFTY CE at Rs 0.05) through the proxy. Before 09:15 Kite
        refuses it as 'market closed' - that refusal comes AFTER the static-IP
        check, so it proves the route. An order id (market open) is cancelled.
        Proxy, connection or IP/permission errors block live orders today.
        """
        try:
            out = await self.test_order(symbol, quiet=True)
            self.route_ok = now_naive().date()
            await self._say(f"route check OK - order {out['order_id']} placed and cancelled; "
                            f"live trading ON today (loss limit ₹{cfg.LIVE_DAILY_LOSS_LIMIT:,.0f})"
                            f"{await self._funds_line()}")
            return True
        except Exception as exc:
            text = str(exc)
            low = text.lower()
            bad = (not cfg.KITE_ORDER_PROXY
                   or any(k in low for k in ("proxy", "407", "connection", "timed out", "timeout",
                                             " ip", "ip ", "whitelist", "permission", "not allowed",
                                             "token", "ssl")))
            if not bad and any(k in low for k in ("market", "closed", "amo", "gtt", "session")):
                self.route_ok = now_naive().date()
                await self._say(f"route check OK - Kite answered through the static IP "
                                f"('{text[:120]}'); live trading ON today "
                                f"(loss limit ₹{cfg.LIVE_DAILY_LOSS_LIMIT:,.0f})"
                                f"{await self._funds_line()}")
                return True
            self.route_bad = now_naive().date()
            await self._say(f"route check FAILED - {text[:200]} - NO live orders today. "
                            f"Check the droplet proxy, the Kite IP whitelist and KITE_ORDER_PROXY.")
            return False

    # ---------------------------------------------------------------- test
    async def test_order(self, symbol: str = "NIFTY 50", quiet: bool = False) -> Dict:
        """BUY LIMIT far below the market for an ATM CE, then cancel it."""
        spot = await self.feed.get_live_quote(symbol, use_futures=False)
        price_now = float(spot["ltp"])
        expiries = await self.feed.get_expiries(symbol)
        expiry = sorted(e["date"] for e in expiries if e.get("date"))[0]
        strikes = await self.feed.get_strikes(symbol, {"date": expiry}, "CE")
        strike = min(strikes, key=lambda k: abs(k - price_now))
        row = self.feed._option_contract(symbol, expiry, int(round(strike)), "CE")
        if not row:
            raise RuntimeError(f"no CE contract for {symbol} {expiry} {strike}")
        c = self.contract(int(row["instrument_token"]))
        qty = c["lot_size"]
        price = c["tick"]                                   # 0.05: can never fill
        rid = self._record(signal_id=0, leg="TEST", side="BUY", exchange=c["exchange"],
                           tradingsymbol=c["tradingsymbol"], qty=qty, order_type="LIMIT",
                           price=price, status="PLACING")
        try:
            oid = str(await self._k(lambda: self.client().place_order(
                variety="regular", exchange=c["exchange"], tradingsymbol=c["tradingsymbol"],
                transaction_type="BUY", quantity=qty, product=cfg.LIVE_PRODUCT, order_type="LIMIT",
                price=price, validity="DAY", tag=cfg.LIVE_ORDER_TAG), "test buy"))
        except Exception as exc:
            self._update(rid, status="ERROR", message=f"{type(exc).__name__}: {exc}"[:300])
            raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
        self._update(rid, order_id=oid, status="OPEN")
        await asyncio.sleep(3)
        st = (await self._order(oid)).get("status")
        if st not in TERMINAL:
            await self._k(lambda: self.client().cancel_order("regular", oid), "test cancel")
            await asyncio.sleep(2)
        final = await self._order(oid)
        if final.get("status") == "COMPLETE":          # cannot happen at Rs 0.05 - say so loudly
            await self._say(f"TEST ORDER FILLED {c['tradingsymbol']} - sell it in Kite")
        self._update(rid, status=final.get("status"), message=final.get("status_message"))
        out = {"order_id": oid, "contract": c["tradingsymbol"], "status_after_place": st,
               "final": final.get("status"), "message": final.get("status_message")}
        if not quiet:
            await self._say(f"test order {out}")
        return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if "--test-order" in sys.argv:
        sym = sys.argv[sys.argv.index("--test-order") + 1] if len(sys.argv) > sys.argv.index("--test-order") + 1 else "NIFTY 50"

        async def _main():
            from database import init_db
            from feed_kite import KiteFeed
            init_db()
            feed = KiteFeed()
            if not await feed.connect():
                raise SystemExit("Kite not connected")
            print("TEST", await LiveTrader(feed).test_order(sym))
        asyncio.run(_main())
