"""MLB Props Scanner API — Vercel serverless."""

import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="MLB Props Scanner")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "")
ODDS_BASE = "https://api.the-odds-api.com/v4"

MLB_PROP_MARKETS = [
    "pitcher_strikeouts",
    "batter_home_runs",
    "batter_hits",
    "batter_total_bases",
    "batter_rbis",
    "batter_runs_scored",
    "batter_stolen_bases",
    "pitcher_outs",
]

BOOKMAKERS = [
    "pinnacle", "fanduel", "draftkings", "betmgm", "caesars",
    "bet365", "bovada", "betonlineag", "williamhill_us",
]

BOOK_WEIGHTS = {
    "pinnacle": 3.0, "bet365": 1.5, "draftkings": 1.5, "fanduel": 1.5,
    "betmgm": 1.2, "caesars": 1.2, "bovada": 1.0, "betonlineag": 1.0,
    "williamhill_us": 1.0,
}

# ── Devigging ────────────────────────────────────────────────────────────

def devig_multiplicative(pa: float, pb: float):
    total = pa + pb
    if total <= 0:
        return 0.5, 0.5
    return pa / total, pb / total


def devig_power(pa: float, pb: float, tol=1e-8, max_iter=100):
    if pa <= 0 or pb <= 0:
        return devig_multiplicative(pa, pb)
    lo, hi = 0.01, 10.0
    for _ in range(max_iter):
        k = (lo + hi) / 2
        val = pa ** k + pb ** k
        if abs(val - 1.0) < tol:
            break
        if val > 1.0:
            lo = k
        else:
            hi = k
    k = (lo + hi) / 2
    a, b = pa ** k, pb ** k
    total = a + b
    return (a / total, b / total) if total > 0 else devig_multiplicative(pa, pb)


def decimal_to_prob(dec: float) -> float:
    return 1.0 / dec if dec > 1.0 else 0.5


# ── Fair value computation ───────────────────────────────────────────────

@dataclass
class PropOpp:
    player: str
    stat: str
    line: float
    side: str
    over_fair: float
    under_fair: float
    num_books: int
    primary_book: str
    books: list = field(default_factory=list)


def compute_fair_value(player: str, stat: str, line: float, bookmakers_data: list[dict]) -> Optional[PropOpp]:
    """Compute fair value for a player prop across all bookmakers."""
    book_lines = []
    player_lower = player.lower().strip()

    for bm in bookmakers_data:
        book_key = bm.get("key", "")
        for market in bm.get("markets", []):
            if market.get("key") != stat:
                continue
            for outcome in market.get("outcomes", []):
                desc = (outcome.get("description") or "").lower().strip()
                point = outcome.get("point")
                if not _name_match(desc, player_lower):
                    continue
                if point is None or abs(float(point) - line) > 0.01:
                    continue
                name = (outcome.get("name") or "").lower()
                price = outcome.get("price")
                if price and price > 1.0 and "over" in name:
                    under_price = _find_counter(market["outcomes"], desc, point, "under")
                    if under_price:
                        book_lines.append({"book": book_key, "over": price, "under": under_price})
                    break

    if len(book_lines) < 2:
        return None

    # Pinnacle first
    pinnacle = next((bl for bl in book_lines if bl["book"] == "pinnacle"), None)
    if pinnacle:
        op, up = devig_power(decimal_to_prob(pinnacle["over"]), decimal_to_prob(pinnacle["under"]))
    else:
        # Weighted median
        probes = []
        for bl in book_lines:
            op, up = devig_power(decimal_to_prob(bl["over"]), decimal_to_prob(bl["under"]))
            w = BOOK_WEIGHTS.get(bl["book"], 1.0)
            probes.append((op, w))
        probes.sort(key=lambda x: x[0])
        tw = sum(w for _, w in probes)
        cum = 0.0
        op = probes[0][0]
        for p, w in probes:
            cum += w
            if cum >= tw / 2:
                op = p
                break
        up = 1.0 - op

    return PropOpp(
        player=player, stat=stat, line=line, side="",
        over_fair=op, under_fair=up,
        num_books=len(book_lines),
        primary_book=pinnacle["book"] if pinnacle else "consensus",
        books=[bl["book"] for bl in book_lines],
    )


def _name_match(desc: str, target: str) -> bool:
    if target in desc:
        return True
    parts = target.split()
    if len(parts) >= 2:
        last = parts[-1]
        fi = parts[0][0]
        if f"{fi}. {last}" in desc or f"{fi} {last}" in desc:
            return True
    return False


def _find_counter(outcomes, desc, point, target_name):
    dl = desc.lower().strip()
    for o in outcomes:
        if (
            (o.get("description") or "").lower().strip() == dl
            and o.get("point") is not None
            and abs(float(o["point"]) - point) < 0.01
            and target_name in (o.get("name") or "").lower()
        ):
            return o.get("price")
    return None


# ── API Endpoints ────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {"ok": True, "key_set": bool(ODDS_API_KEY)}


@app.get("/api/scan")
async def scan_props(
    min_edge: float = 3.0,
    max_price: int = 75,
    min_books: int = 2,
):
    """Fetch MLB props from Odds API, compute fair values, return +EV opps."""
    if not ODDS_API_KEY:
        return {"ok": False, "error": "ODDS_API_KEY not set"}

    start = time.time()

    async with httpx.AsyncClient(timeout=30) as client:
        # 1. Get today's MLB events
        resp = await client.get(f"{ODDS_BASE}/sports/baseball_mlb/events", params={"apiKey": ODDS_API_KEY})
        if resp.status_code != 200:
            return {"ok": False, "error": f"Events fetch failed: {resp.status_code}"}
        events = resp.json()

        if not events:
            return {"ok": True, "opportunities": [], "events": 0, "message": "No MLB games today"}

        # 2. Fetch props for each event
        markets_str = ",".join(MLB_PROP_MARKETS)
        books_str = ",".join(BOOKMAKERS)
        all_bookmakers = []
        event_info = []
        quota_used = 0
        quota_remaining = 0

        for event in events:
            eid = event.get("id", "")
            if not eid:
                continue
            try:
                resp = await client.get(
                    f"{ODDS_BASE}/sports/baseball_mlb/events/{eid}/odds",
                    params={
                        "apiKey": ODDS_API_KEY,
                        "markets": markets_str,
                        "oddsFormat": "decimal",
                        "bookmakers": books_str,
                    },
                )
                qu = resp.headers.get("x-requests-used")
                qr = resp.headers.get("x-requests-remaining")
                if qu:
                    quota_used = int(qu)
                if qr:
                    quota_remaining = int(qr)

                if resp.status_code == 429:
                    break
                if resp.status_code != 200:
                    continue
                data = resp.json()
                bms = data.get("bookmakers", [])
                for bm in bms:
                    bm["_event_id"] = eid
                    bm["_home"] = event.get("home_team", "")
                    bm["_away"] = event.get("away_team", "")
                    bm["_time"] = event.get("commence_time", "")
                all_bookmakers.extend(bms)
                event_info.append({
                    "id": eid,
                    "home": event.get("home_team", ""),
                    "away": event.get("away_team", ""),
                    "time": event.get("commence_time", ""),
                })
            except Exception:
                continue

    # 3. Build player/stat/line index
    player_lines: dict[str, dict] = {}  # key: "player|stat|line" -> {over_fair, under_fair, ...}

    # Collect all unique player/stat/line combos
    combos = set()
    for bm in all_bookmakers:
        for market in bm.get("markets", []):
            stat = market.get("key", "")
            for outcome in market.get("outcomes", []):
                player = outcome.get("description", "")
                point = outcome.get("point")
                if player and point is not None:
                    combos.add((player, stat, float(point)))

    # 4. Compute fair values
    opportunities = []
    for player, stat, line in combos:
        fv = compute_fair_value(player, stat, line, all_bookmakers)
        if not fv or fv.num_books < min_books:
            continue

        over_fair_cents = round(fv.over_fair * 100)
        under_fair_cents = round(fv.under_fair * 100)

        # Find best available prices across books for display
        best_over_price = None
        best_under_price = None
        best_over_book = ""
        best_under_book = ""

        for bm in all_bookmakers:
            bk = bm.get("key", "")
            for market in bm.get("markets", []):
                if market.get("key") != stat:
                    continue
                for outcome in market.get("outcomes", []):
                    desc = (outcome.get("description") or "").lower().strip()
                    if not _name_match(desc, player.lower().strip()):
                        continue
                    pt = outcome.get("point")
                    if pt is None or abs(float(pt) - line) > 0.01:
                        continue
                    name = (outcome.get("name") or "").lower()
                    dec_price = outcome.get("price", 0)
                    if dec_price <= 1.0:
                        continue
                    implied = round((1.0 / dec_price) * 100)
                    if "over" in name:
                        if best_over_price is None or implied < best_over_price:
                            best_over_price = implied
                            best_over_book = bk
                    elif "under" in name:
                        if best_under_price is None or implied < best_under_price:
                            best_under_price = implied
                            best_under_book = bk

        # Check for +EV on over side
        if best_over_price is not None and best_over_price <= max_price:
            edge = over_fair_cents - best_over_price
            edge_pct = edge / over_fair_cents * 100 if over_fair_cents > 0 else 0
            if edge >= min_edge:
                ev = fv.over_fair * 100 - best_over_price
                opportunities.append({
                    "player": player,
                    "stat": _stat_label(stat),
                    "stat_key": stat,
                    "line": line,
                    "side": "Over",
                    "fair_cents": over_fair_cents,
                    "best_price": best_over_price,
                    "best_book": best_over_book,
                    "edge_cents": round(edge, 1),
                    "edge_pct": round(edge_pct, 1),
                    "ev_per_contract": round(ev, 1),
                    "num_books": fv.num_books,
                    "source": fv.primary_book,
                    "books": fv.books,
                })

        # Check for +EV on under side
        if best_under_price is not None and best_under_price <= max_price:
            edge = under_fair_cents - best_under_price
            edge_pct = edge / under_fair_cents * 100 if under_fair_cents > 0 else 0
            if edge >= min_edge:
                ev = fv.under_fair * 100 - best_under_price
                opportunities.append({
                    "player": player,
                    "stat": _stat_label(stat),
                    "stat_key": stat,
                    "line": line,
                    "side": "Under",
                    "fair_cents": under_fair_cents,
                    "best_price": best_under_price,
                    "best_book": best_under_book,
                    "edge_cents": round(edge, 1),
                    "edge_pct": round(edge_pct, 1),
                    "ev_per_contract": round(ev, 1),
                    "num_books": fv.num_books,
                    "source": fv.primary_book,
                    "books": fv.books,
                })

    # Sort by edge descending
    opportunities.sort(key=lambda x: x["edge_cents"], reverse=True)

    elapsed = round(time.time() - start, 2)
    return {
        "ok": True,
        "opportunities": opportunities,
        "events": len(events),
        "event_info": event_info,
        "total_props_scanned": len(combos),
        "scan_time_seconds": elapsed,
        "quota_used": quota_used,
        "quota_remaining": quota_remaining,
    }


@app.get("/api/events")
async def get_events():
    """Get today's MLB events."""
    if not ODDS_API_KEY:
        return {"ok": False, "error": "ODDS_API_KEY not set"}

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(f"{ODDS_BASE}/sports/baseball_mlb/events", params={"apiKey": ODDS_API_KEY})
        if resp.status_code != 200:
            return {"ok": False, "error": f"Status {resp.status_code}"}
        events = resp.json()
    return {"ok": True, "events": events}


@app.get("/api/raw-odds/{event_id}")
async def get_raw_odds(event_id: str):
    """Get raw prop odds for a specific event."""
    if not ODDS_API_KEY:
        return {"ok": False, "error": "ODDS_API_KEY not set"}

    markets_str = ",".join(MLB_PROP_MARKETS)
    books_str = ",".join(BOOKMAKERS)

    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(
            f"{ODDS_BASE}/sports/baseball_mlb/events/{event_id}/odds",
            params={
                "apiKey": ODDS_API_KEY,
                "markets": markets_str,
                "oddsFormat": "decimal",
                "bookmakers": books_str,
            },
        )
        if resp.status_code != 200:
            return {"ok": False, "error": f"Status {resp.status_code}"}
        return {"ok": True, "data": resp.json()}


def _stat_label(key: str) -> str:
    labels = {
        "pitcher_strikeouts": "Strikeouts",
        "batter_home_runs": "Home Runs",
        "batter_hits": "Hits",
        "batter_total_bases": "Total Bases",
        "batter_rbis": "RBIs",
        "batter_runs_scored": "Runs",
        "batter_stolen_bases": "Stolen Bases",
        "pitcher_outs": "Pitcher Outs",
    }
    return labels.get(key, key)
