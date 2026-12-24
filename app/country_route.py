"""Turn a destination picked as a whole country into a city-by-city route.

A country row has one centre point, and the catalogue search is a 50 km circle around it.
Malaysia's centre (2.5, 112.5) lies in the sea between the peninsula and Borneo, so a
"Malaysia" trip found no catalogue place, Web research found names it could not place, and
every stop was saved with no location. Before planning, each COUNTRY destination is replaced
by consecutive stays in its travel regions (Kuala Lumpur, then Penang), and the rest of the
pipeline plans those like any destination the traveller picked.
"""
from __future__ import annotations
import logging, math
from datetime import date, timedelta
from typing import Any

from .candidates import destination_dates
from .geo import haversine_km
from .prompts import preferences_block

logger = logging.getLogger(__name__)

MAX_STOPS = 4
# Regions with fewer catalogue places than this are a poor base: the planner would rely on
# Web research alone. The model may still pick one the traveller asked for by name.
MIN_PLACES = 20


def stop_count(days: int, available: int) -> int:
    """About one base every three days: 1-3 days one city, 4-6 two, 7-9 three, then four."""
    return max(1, min(MAX_STOPS, available, math.ceil(days / 3)))


def fallback_route(regions: list[dict], days: int) -> list[dict]:
    """Code-only route when the model gives no usable answer: the best covered, most important
    regions, visited nearest-first from the top one, days split as evenly as possible."""
    usable = [r for r in regions if (r.get("placeCount") or 0) >= MIN_PLACES] or \
             [r for r in regions if (r.get("placeCount") or 0) > 0] or list(regions)
    ranked = sorted(usable, key=lambda r: (-(r.get("priority") or 0), -(r.get("placeCount") or 0)))
    picked = ranked[:stop_count(days, len(ranked))]
    ordered = [picked.pop(0)] if picked else []
    while picked:
        last = ordered[-1]
        nxt = min(picked, key=lambda r: haversine_km(last, r))
        picked.remove(nxt)
        ordered.append(nxt)
    base, extra = divmod(days, len(ordered)) if ordered else (0, 0)
    return [{"region": r, "days": base + (1 if i < extra else 0)} for i, r in enumerate(ordered)]


def parse_route(answer: Any, regions: list[dict], days: int) -> list[dict] | None:
    """The model's {"stops":[{"id":"r2","days":3},...]} as route rows, or None when it does not
    name known regions with whole days adding up to the stay."""
    if not isinstance(answer, dict) or not isinstance(answer.get("stops"), list):
        return None
    by_ref = {f"r{i}": r for i, r in enumerate(regions, start=1)}
    route, seen = [], set()
    for stop in answer["stops"]:
        if not isinstance(stop, dict):
            return None
        ref, n = str(stop.get("id") or ""), stop.get("days")
        if ref not in by_ref or ref in seen or not isinstance(n, int) or n < 1:
            return None
        seen.add(ref)
        route.append({"region": by_ref[ref], "days": n})
    if not route or len(route) > MAX_STOPS or sum(r["days"] for r in route) != days:
        return None
    return route


def build_route_prompt(req: dict[str, Any], locale: str | None, country: str, days: int) -> str:
    return f"""You choose the cities for a trip planner. Return JSON only.

## Input
The travel regions of {country} as a list of {{"id","name","lat","lng","places"}}; places = how many places OnDetour knows there (0 = none: avoid it unless the traveller names it).

## Task
The trip is {days} days in {country}. Pick 1 to {MAX_STOPS} regions to stay in and give each a whole number of days; the days must add up to exactly {days}.
1. Regions the traveller names or clearly asks for come first.
2. Otherwise the classic first-visit route for this country, matched to the traveller's interests (beach, food, nature, culture...).
3. About one region every three days: do not rush 4 cities into 4 days, and do not keep a long trip in one city.
4. Order the stops as one route without backtracking, using lat/lng.
5. Prefer regions with many places.
Output: {{"stops":[{{"id":"r1","days":3}},{{"id":"r4","days":2}}]}}

{preferences_block(req, locale)}"""


async def plan_route(model, req: dict[str, Any], locale: str, country: str, regions: list[dict], days: int) -> list[dict]:
    payload = [{"id": f"r{i}", "name": r["name"], "lat": round(float(r["latitude"]), 3),
                "lng": round(float(r["longitude"]), 3), "places": r.get("placeCount") or 0}
               for i, r in enumerate(regions, start=1)]
    route = None
    try:
        answer = await model.json(build_route_prompt(req, locale, country, days), payload, max_tokens=800,
                                  temperature=0.2, cache=False, operation="PLAN_COUNTRY_ROUTE")
        route = parse_route(answer, regions, days)
        if route is None:
            logger.warning("country route %s: unusable model answer %s; using the code route", country, answer)
    except Exception as e:  # the code route below still gives a sensible trip
        logger.warning("country route %s: model call failed (%s); using the code route", country, e)
    return route or fallback_route(regions, days)


def split_destination(d: dict, route: list[dict]) -> list[dict]:
    """Consecutive stays covering the destination's dates, one per route stop."""
    country = str(d.get("name") or "").strip()
    start = date.fromisoformat(d["startDate"])
    out, offset = [], 0
    for stop in route:
        r = stop["region"]
        first = start + timedelta(days=offset)
        last = first + timedelta(days=stop["days"] - 1)
        offset += stop["days"]
        name = r["name"] if not country or country.lower() in r["name"].lower() else f"{r['name']}, {country}"
        out.append({**d, "name": name, "latitude": float(r["latitude"]), "longitude": float(r["longitude"]),
                    "locationImageId": str(r["locationImageId"]), "startDate": first.isoformat(),
                    "endDate": last.isoformat(), "countryLocationImageId": d.get("locationImageId")})
    return out


async def expand_country_destinations(java, model, req: dict[str, Any], locale: str) -> list[dict]:
    """The request's destinations with every COUNTRY one replaced by its city route. A failed
    lookup keeps the destination as it was (the old behaviour), never fails the job."""
    out: list[dict] = []
    for d in req["destinations"]:
        image_id = d.get("locationImageId")
        regions: list[dict] = []
        if image_id:
            try:
                regions = [r for r in await java.country_regions(image_id)
                           if r.get("latitude") is not None and r.get("longitude") is not None]
            except Exception as e:
                logger.warning("country regions lookup failed for %s: %s", d.get("name"), e)
        if not regions:
            out.append(d)
            continue
        days = len(destination_dates(d)) or 1
        country = str(d.get("name") or req.get("cityName") or "").strip()
        route = await plan_route(model, req, locale, country, regions, days)
        stays = split_destination(d, route)
        logger.info("country %s (%d days) -> %s", country, days,
                    [(s["name"], s["startDate"], s["endDate"]) for s in stays])
        out.extend(stays)
    return out
