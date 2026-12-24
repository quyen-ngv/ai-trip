"""LangGraph pipeline for one AI trip job.

validate -> retrieve -> [select_candidates | web_research] -> curate_web -> resolve_places
         -> plan -> verify -> commit

The AI owns the itinerary: ONE call per destination returns places, days, times, order, rest
blocks and all wording. Before that, a cheap call reads the WHOLE catalogue of the destination
and picks the rows that fit the traveller's request (free text included); code then only
guards the shortlist (meals, diversity, pinned social rows, Web slots). Web research runs in
parallel and only for the groups the catalogue cannot cover. Code fetches the editable rules
from the `config` table, guards the result against what Java's commit rejects, and logs checks.
If a model fails, a code-only fallback (quality ranking, scheduler.py) still produces a trip.
"""
from __future__ import annotations
import asyncio, logging, time
from datetime import date
from typing import Any, TypedDict
import httpx
from langgraph.graph import StateGraph, START, END
from . import ai_log, config
from .candidates import (ALL_GROUPS, FOOD, bucket, diversity_key, group_budget, normalize_group, capacity, compact_for_plan,
                         compact_for_select, destination_dates, is_food, mark_trending, merge, normalize, pace_plan,
                         quality,
                         research_needs, row_key)
from .geo import WEEKDAYS, haversine_km
from .itinerary import (add_time_estimates, append_missing_social_items, apply_social_texts, materialize,
                        social_trip_text)
from .country_route import expand_country_destinations
from .llm import CachedModel
from .prompts import (DEFAULT_DESCRIPTION_MAX_CHARS, KEY_DESCRIPTION_MAX_CHARS, build_itinerary_prompt,
                      build_select_prompt)
from .research import WebResearcher
from .scheduler import intercity_transport, schedule_destination
from .validators import check, finalize, strip_internal

logger = logging.getLogger(__name__)


class State(TypedDict, total=False):
    job: dict[str, Any]
    cfg: dict[str, str]
    inventories: list[list[dict]]
    selected: list[list[str]]
    raw_web: list[list[dict]]
    curated_web: list[list[dict]]
    items: list[dict]
    description: str
    violations: list[str]


class JavaClient:
    def __init__(self, job: dict[str, Any], token: str):
        self.job, self.token = job, token

    @property
    def root(self) -> str:
        return self.job["callbackBaseUrl"].rstrip("/") + f"/v1/api/internal/ai-trip-generations/{self.job['jobId']}"

    @property
    def headers(self) -> dict[str, str]:
        return {"X-Internal-Token": self.token, "X-Attempt-Id": self.job["attemptId"]}

    async def event(self, stage: str, progress: int, key: str, status: str = "RUNNING", error: str | None = None,
                    params: dict | None = None) -> None:
        body = {"attemptId": self.job["attemptId"], "stage": stage, "status": status, "progress": progress,
                "messageKey": key, "params": params or {}, "errorMessage": error}
        async with httpx.AsyncClient(timeout=30) as c:
            (await c.post(self.root + "/events", headers=self.headers, json=body)).raise_for_status()

    async def config(self) -> dict[str, str]:
        """Editable prompt rules from the `config` table (label AI_TRIP). Empty dict on any failure."""
        try:
            async with httpx.AsyncClient(timeout=15) as c:
                r = await c.get(self.root + "/config", headers=self.headers)
                r.raise_for_status()
                data = r.json().get("data") or {}
                return {str(k): str(v) for k, v in data.items() if v is not None}
        except Exception as e:
            logger.warning("config fetch failed, using built-in rules: %s", e)
            return {}

    async def candidates(self, d: dict, groups: list[str], limit: int) -> list[dict]:
        # locationImageId pins the search to the destination's tourist area (Da Nang without Hoi An).
        body = {"latitude": d["latitude"], "longitude": d["longitude"], "placeGroups": groups, "limit": limit,
                "locationImageId": d.get("locationImageId")}
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(self.root + "/candidates", headers=self.headers, json=body)
            r.raise_for_status()
            return r.json().get("data") or []

    async def trending(self, d: dict, groups: list[str]) -> list[dict]:
        """The destination's places travellers used most in the last 7 and 30 days, as catalogue
        rows with the counts. Extra context only: any failure gives an empty list."""
        body = {"latitude": d["latitude"], "longitude": d["longitude"], "placeGroups": groups,
                "locationImageId": d.get("locationImageId")}
        try:
            async with httpx.AsyncClient(timeout=30) as c:
                r = await c.post(self.root + "/trending", headers=self.headers, json=body)
                r.raise_for_status()
                return r.json().get("data") or []
        except Exception as e:
            logger.warning("trending fetch failed, planning without it: %s", e)
            return []

    async def country_regions(self, location_image_id: str) -> list[dict]:
        """The travel regions of a destination picked as a whole country; [] for any other one."""
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.get(self.root + "/country-regions", headers=self.headers,
                            params={"locationImageId": location_image_id})
            r.raise_for_status()
            return r.json().get("data") or []

    async def resolve_candidates(self, d: dict, candidates: list[dict]) -> list[dict]:
        if not candidates:
            return []
        body = {
            "latitude": d["latitude"], "longitude": d["longitude"], "locationImageId": d.get("locationImageId"),
            "candidates": [{
                "candidateId": row.get("candidateId"), "title": row.get("title"),
                "placeGroup": row.get("placeGroup"),
            } for row in candidates],
        }
        async with httpx.AsyncClient(timeout=90) as c:
            r = await c.post(self.root + "/resolve-candidates", headers=self.headers, json=body)
            r.raise_for_status()
            return r.json().get("data") or []

    async def ai_call(self, entry: dict) -> Any:
        """One AI provider call for the call log. Short timeout: the log must not slow the job.
        Java answers with the user's credit status (see ai_log.credit_exhausted)."""
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.post(self.root + "/ai-calls", headers=self.headers, json=entry)
            r.raise_for_status()
            data = r.json() if r.content else {}
            return data.get("data") if isinstance(data, dict) else None

    async def commit(self, items: list[dict], description: str, destinations: list[dict] | None = None) -> Any:
        body = {"attemptId": self.job["attemptId"], "items": items, "tripDescription": description}
        if destinations:
            body["destinations"] = destinations
        async with httpx.AsyncClient(timeout=90) as c:
            r = await c.post(self.root + "/commit", headers=self.headers, json=body)
            if r.status_code != 200:
                logger.error("commit failed: %s %s", r.status_code, r.text[:500])
                r.raise_for_status()
            data = r.json()
            meta = data.get("meta") or {}
            if meta.get("code") and meta["code"] != 200000:
                raise RuntimeError(meta.get("message") or "commit rejected")
            return data.get("data")


# ------------------------------------------------------------------ helpers
def _day_number(first_start: date, d: date) -> int:
    return (d - first_start).days + 1


def _validate_destinations(dests: list[dict]) -> None:
    prev_start = None
    for d in dests:
        start, end = date.fromisoformat(d["startDate"]), date.fromisoformat(d["endDate"])
        if end < start:
            raise RuntimeError(f"Destination '{d.get('name') or ''}' has endDate before startDate")
        if prev_start is not None and start < prev_start:
            raise RuntimeError("Destinations are not in chronological order")
        prev_start = start


def _resolve_dest_dates(dests: list[dict]) -> list[list[date]]:
    """Each destination's dates, with shared handover days given to exactly one of them.

    When destination i starts on the day destination i-1 ends, both would otherwise plan a
    full day for the same dayNumber. The arriving destination keeps the day (the traveller
    spends its afternoon/evening there); a 1-day destination keeps its only day and the
    other side gives up instead."""
    all_dates = [destination_dates(d) for d in dests]
    for i in range(1, len(all_dates)):
        prev, cur = all_dates[i - 1], all_dates[i]
        while cur and prev and cur[0] <= prev[-1]:
            if len(prev) > 1 or len(cur) == 1:
                if cur[0] == prev[-1]:
                    prev.pop()
                else:
                    cur.pop(0)
            else:
                cur.pop(0)
    return all_dates


def _spread_by_group(rows: list[dict], limit: int, key=quality) -> list[dict]:
    """Round-robin over kinds (the group, or the sub-type family for sights) so one dominant
    kind cannot crowd out the others."""
    kinds: dict[str, list[dict]] = {}
    for row in rows:
        kinds.setdefault(diversity_key(row), []).append(row)
    groups = {g: sorted(v, key=key, reverse=True) for g, v in kinds.items()}
    out: list[dict] = []
    while len(out) < limit and any(groups.values()):
        for g in list(groups):
            if groups[g] and len(out) < limit:
                out.append(groups[g].pop(0))
    return out


def _located_first(row: dict) -> bool:
    return row.get("latitude") is not None


def shortlist(rows: list[dict], pace: str | None, days: int,
              preferred: set[str] | None = None) -> tuple[list[dict], list[dict]]:
    """Compact candidate set for the model: enough food for 3 meals/day with breakfast-capable
    venues guaranteed, and activities spread across groups. No LLM call here.

    `preferred` holds the row keys the cheap selection call judged to fit the traveller's
    request; they rank ahead of everything else, and `quality` (rating, reviews, score) only
    orders rows within the same tier. Without a selection (model failure) quality decides alone.

    Web-research rows carry no rating, so ranking by `quality` alone always put them last and
    a well-stocked catalogue cut every one of them. Up to a quarter of the food slots and a third
    of the activity slots are reserved for them (located rows first); the caps are unchanged."""
    cap = capacity(pace, days)
    picked = preferred or set()

    def rank(r: dict) -> tuple[bool, float]:
        return (row_key(r) in picked, quality(r))

    social = [r for r in rows if r.get("source") == "social"]
    food_all = sorted((r for r in rows if is_food(r)), key=rank, reverse=True)
    social_food = [r for r in social if is_food(r)]
    food_limit = max(16, cap["meals"] * 3)
    web_food = sorted((r for r in food_all if r.get("source") == "web"), key=_located_first, reverse=True)
    breakfasty = [r for r in food_all if "breakfast" in (r.get("meals") or []) or _looks_breakfast(r)]
    food, seen = [], set()
    for r in [*web_food[: max(2, food_limit // 4)], *breakfasty[: max(4, days * 2)], *food_all]:
        key = row_key(r)
        if key not in seen:
            seen.add(key)
            food.append(r)
    food = food[:food_limit]
    # A social row is pinned by the source video and must never be removed by the catalogue cap.
    food = social_food + [r for r in food if r not in social_food]
    acts_limit = max(14, int(cap["activities"] * 3))
    acts = [r for r in social if not is_food(r) and r["placeGroup"] != "ACCOMMODATION"]
    taken = {row_key(r) for r in acts}
    pool = [r for r in rows if r.get("source") != "social" and not is_food(r)
            and r["placeGroup"] != "ACCOMMODATION"]
    web_acts = _spread_by_group([r for r in pool if r.get("source") == "web"], acts_limit // 3, key=_located_first)
    web_acts = [r for r in web_acts if row_key(r) not in taken]
    taken |= {row_key(r) for r in web_acts}
    rest = [r for r in pool if row_key(r) not in taken]
    # Picked rows fill the list before any unpicked one. Spreading all rows together gave every kind
    # a turn, so a kind the selection skipped (sandwich shops, a photo booth, a government office
    # filed as sights) took slots from picked landmarks (prod 2026-11-01, Hội An: Chùa Cầu, Mỹ Sơn,
    # the Fujian hall and the Ký Ức show were picked and never reached the planner).
    room = acts_limit - len(web_acts)
    chosen = _spread_by_group([r for r in rest if row_key(r) in picked], room, key=rank)
    acts += web_acts + chosen + _spread_by_group([r for r in rest if row_key(r) not in picked],
                                                 room - len(chosen), key=rank)
    return food, acts


def resolve_refs(ai: Any, refs: dict[str, str]) -> Any:
    """Map the planner's short refs ("f3") back to row keys so `materialize` sees real ids.
    Unknown refs are left as they are; `materialize` drops them with a note."""
    if not isinstance(ai, dict) or not isinstance(ai.get("days"), list):
        return ai
    for day in ai["days"]:
        if not isinstance(day, dict) or not isinstance(day.get("stops"), list):
            continue
        for stop in day["stops"]:
            if not isinstance(stop, dict) or stop.get("rest"):
                continue
            ref = str(stop.get("id") or stop.get("candidateId") or stop.get("placeId") or "")
            if ref in refs:
                stop["candidateId"] = refs[ref]
    return ai


def _destination_center(destination: dict, rows: list[dict]) -> dict:
    latitude, longitude = destination.get("latitude"), destination.get("longitude")
    if latitude is not None and longitude is not None:
        return {"latitude": float(latitude), "longitude": float(longitude)}
    for row in rows:
        if row.get("latitude") is not None and row.get("longitude") is not None:
            return {"latitude": row["latitude"], "longitude": row["longitude"]}
    return {"latitude": 0.0, "longitude": 0.0}


def _research_destination_input(destination: dict, fallback_name: str | None = None) -> dict:
    """Guarantee usable AI Web-research context without changing the persisted request.

    The V2 contract validates coordinates but makes ``destinations[].name`` optional.  A blank
    name used to make the researcher return before creating a query. Use the primary city name
    when available; for later unnamed destinations the planner receives coordinate context too.
    """
    out = dict(destination)
    name = str(out.get("name") or "").strip() or str(fallback_name or "").strip()
    if not name and out.get("latitude") is not None and out.get("longitude") is not None:
        name = f"{float(out['latitude']):.5f},{float(out['longitude']):.5f}"
    out["name"] = name
    return out


def candidate_limit(group: str, pace: str | None, days: int) -> int:
    """Catalogue rows to fetch for one group of one destination.

    The shortlist grows with the trip (9 food rows a day, 3 per planned stop), so the fetch
    does too: the configured base covers a short trip, and a long one gets about four times
    what its shortlist keeps, capped at what the Java endpoint accepts."""
    cap = capacity(pace, max(1, days))
    need = max(16, cap["meals"] * 3) if group == FOOD else max(14, int(cap["activities"] * 3))
    return min(500, max(group_budget(group, config.CANDIDATES_PER_GROUP), need * 4))


def description_chars(configured: int, days: int) -> int:
    """Per-stop guide length for one destination. Every stop of every day is written in one model
    call, so a long stay gets shorter guides rather than an answer cut off at the token limit."""
    budget = 600 if days <= 7 else 450 if days <= 12 else 320
    return max(80, min(configured, budget))


def plan_max_tokens(days: int, chars: int) -> int:
    """About 8 stops a day, each ~chars/2.5 tokens of text plus ~30 of JSON, a fixed part for the
    trip overview, and room for reasoning: thinking models (Claude, GPT-5) count their thinking
    against this cap, and a 2-day plan capped at 12,000 was cut off before its JSON closed, which
    sent it to the code-only fallback (generic notes, "Travel to …" rows)."""
    per_day = 8 * (int(chars / 2.5) + 30)
    return max(30000, min(48000, 3500 + REASONING_TOKENS + per_day * days))


# Headroom for the model's own reasoning, on top of the answer itself.
REASONING_TOKENS = 10000


def plan_timeout_seconds(days: int) -> int:
    """Long answers take longer to generate: three minutes plus 30 seconds a day, at most ten. A
    2-day plan on Claude Sonnet took 90 s to write 12,000 tokens, so the larger token cap needs
    the longer wait."""
    return min(600, 180 + 30 * days)


# The planner reasons at medium effort: the plan is long structured output, and at the provider's
# default (high) Claude spent the whole token cap thinking before the JSON closed.
PLAN_REASONING_EFFORT = "medium"


def _has_days(answer: Any) -> bool:
    return isinstance(answer, dict) and isinstance(answer.get("days"), list) and bool(answer["days"])


def _looks_breakfast(r: dict) -> bool:
    from .candidates import meal_hint
    return "breakfast" in meal_hint(r)


FALLBACK_DESC = {
    "vi": "Lịch trình được cân bằng theo sở thích, khoảng cách di chuyển và giờ mở cửa của từng địa điểm.",
    "en": "An itinerary balanced around your interests, travel distances and each place's opening hours.",
}


# ------------------------------------------------------------------ graph
async def build_workflow(job: dict[str, Any], token: str):
    java = JavaClient(job, token)
    req = job["request"]
    locale = "vi" if (job.get("locale") or "").lower().startswith("vi") else "en"
    research_model = CachedModel("CHEAP_LLM")
    _validate_destinations(req["destinations"])  # fail fast, before any quota-costing LLM/candidate work
    # A whole country (one centre point, often in the sea) becomes consecutive city stays.
    dests = await expand_country_destinations(java, research_model, req, locale)
    pace = req.get("pace") or "BALANCED"
    selected = list(dict.fromkeys(normalize_group(g) for g in (req.get("placeGroups") or []) if g))
    query_groups = list(dict.fromkeys([g for g in selected if g in ALL_GROUPS] + [FOOD])) if selected else ALL_GROUPS
    first_start = date.fromisoformat(dests[0]["startDate"])
    total_days = (date.fromisoformat(dests[-1]["endDate"]) - first_start).days + 1
    dest_dates = _resolve_dest_dates(dests)      # handover days assigned to exactly one destination
    pace_start_minutes = pace_plan(pace)["start"]
    model = CachedModel("QUALITY_LLM", "CHEAP_LLM")

    async def validate(s: State):
        await java.event("VALIDATING", 5, "ai_trip.validating")
        return {"cfg": await java.config()}

    async def retrieve(s: State):
        await java.event("RETRIEVING", 15, "ai_trip.retrieving")

        async def one(i: int, d: dict) -> list[dict]:
            social_context = req.get("socialContext") if isinstance(req.get("socialContext"), dict) else {}
            social_rows = [normalize(r, source="social") for r in (social_context.get("candidates") or [])
                           if isinstance(r, dict)]
            if d.get("latitude") is not None and d.get("longitude") is not None:
                days = len(dest_dates[i]) or 1
                lists, hot = await asyncio.gather(
                    asyncio.gather(*(java.candidates(d, [g], candidate_limit(g, pace, days)) for g in query_groups)),
                    java.trending(d, query_groups))
                # Trending rows mark the catalogue rows they match and add the hot places the
                # catalogue cut-off (overall score) left out.
                catalogue_rows = mark_trending(merge(*([normalize(r) for r in lst] for lst in lists)),
                                               [normalize(r) for r in hot])
            else:
                # An unresolved social destination is still a valid input. The source rows are
                # enough for the planner; do not call Java's coordinate-required catalogue API.
                catalogue_rows = []
            rows = merge(social_rows, catalogue_rows)
            logger.info("retrieve %s: %s", d.get("name"), {g: len(v) for g, v in bucket(rows).items() if v})
            return rows

        return {"inventories": list(await asyncio.gather(*(one(i, d) for i, d in enumerate(dests))))}

    async def select_candidates(s: State):
        """Cheap model reads the whole catalogue of a destination and names the rows that fit
        the request. Failure is not fatal: `shortlist` then ranks by quality alone."""
        # Same stage as retrieve: the app maps it to "finding places", which this still is.
        await java.event("RETRIEVING", 20, "ai_trip.selecting")

        async def one(i: int) -> list[str]:
            rows = [r for r in s["inventories"][i] if r.get("source") != "social"]
            days = len(dest_dates[i])
            if not rows or not days:
                return []
            cap = capacity(pace, days)
            food_count = max(16, cap["meals"] * 3)
            acts_count = max(14, int(cap["activities"] * 3))
            refs: dict[str, str] = {}

            def compact(group_rows: list[dict], prefix: str) -> list[dict]:
                out_rows = []
                for n, r in enumerate(group_rows, start=1):
                    refs[f"{prefix}{n}"] = row_key(r)
                    out_rows.append(compact_for_select(r, f"{prefix}{n}"))
                return out_rows

            food = [r for r in rows if is_food(r)]
            acts = [r for r in rows if not is_food(r) and r["placeGroup"] != "ACCOMMODATION"]
            if len(food) <= food_count and len(acts) <= acts_count:
                return []     # nothing to cut: the planner sees every row anyway
            name = dests[i].get("name") or req.get("cityName") or ""
            system = build_select_prompt(req, locale, name, days, food_count, acts_count)
            payload = {"food": compact(food, "f"), "activities": compact(acts, "a")}
            out = await research_model.json(system, payload, max_tokens=2000, temperature=0.2, cache=False,
                                            operation="SELECT_CANDIDATES")
            if not isinstance(out, dict):
                logger.warning("select %s: model gave no usable answer; ranking by quality", name)
                return []
            ids = [str(x) for key in ("food", "activities") for x in (out.get(key) or []) if isinstance(out.get(key), list)]
            chosen = [refs[x] for x in ids if x in refs]
            logger.info("select %s: %d food + %d activities offered, %d picked", name, len(food), len(acts), len(chosen))
            return chosen

        return {"selected": list(await asyncio.gather(*(one(i) for i in range(len(dests)))))}

    async def web_research(s: State):
        inventories = s["inventories"]
        raw_web: list[list[dict]] = [[] for _ in dests]

        async def report(kind: str, params: dict):
            try:
                await java.event("RESEARCHING", 25, "ai_trip.researching", params=params)
            except Exception as e:  # progress is best effort
                logger.warning("event failed: %s", e)

        # One TOTAL research budget for the whole job, split across the destinations whose
        # catalogue is short (`research_needs` is empty when it is not — then no search at all).
        remaining = float(config.WEB_RESEARCH_BUDGET_SECONDS)
        researching = []
        for i, d in enumerate(dests):
            if not dest_dates[i] or d.get("latitude") is None or d.get("longitude") is None:
                continue
            needs = research_needs(inventories[i], pace, len(dest_dates[i]), selected,
                                   config.WEB_RESEARCH_MIN_CANDIDATES_PER_GROUP)
            if needs:
                researching.append((i, _research_destination_input(d, req.get("cityName") if i == 0 else None), needs))
            else:
                logger.info("research %s: catalogue covers the stay, no Web search", d.get("name"))
        for pos, (i, d, needs) in enumerate(researching):
            if remaining <= 0:
                logger.warning("research budget exhausted; skipping %s (%s)", d.get("name"), needs)
                continue
            destinations_left = len(researching) - pos
            researcher = WebResearcher(
                locale=locale,
                request=req,
                query_model=research_model,
                reporter=report,
            )
            if not researcher.enabled:
                raise RuntimeError("AI Web research is unavailable: configure CHEAP_LLM_* with a Responses/Web Search-capable provider")
            await java.event("RESEARCHING", 25, "ai_trip.researching", params={"destination": d.get("name") or "", "needs": needs})
            started = time.monotonic()
            budget = max(1, int(remaining / destinations_left))
            try:
                # Search is independent of the local catalogue: an existing title still needs
                # citation evidence and Java will later resolve the identity in one controlled step.
                # The researcher stops at `budget` itself and keeps what it found; the outer cap
                # only guards against query planning hanging.
                rows = await asyncio.wait_for(researcher.research_destination(d, needs, [], timeout=budget),
                                              timeout=budget + 30)
            except TimeoutError as exc:
                raise RuntimeError(f"AI Web research timed out for {d.get('name') or 'destination'}") from exc
            remaining -= time.monotonic() - started
            raw_web[i] = rows
        return {"raw_web": raw_web}

    async def curate_web(s: State):
        ai_log.require_credit()   # every model step from here on stops once the user is out of credit
        await java.event("WEB_CURATING", 38, "ai_trip.web_curating")
        curated: list[list[dict]] = []
        for i, rows in enumerate(s.get("raw_web") or []):
            if not rows:
                curated.append([])
                continue
            destination = _research_destination_input(dests[i], req.get("cityName") if i == 0 else None)
            researcher = WebResearcher(locale=locale, request=req, query_model=research_model)
            selected_rows = await researcher.curate_candidates(destination, rows)
            curated.append(selected_rows)
            logger.info("curate %s: %d -> %d Web candidates", destination.get("name"), len(rows), len(selected_rows))
        return {"curated_web": curated}

    async def resolve_places(s: State):
        await java.event("RESOLVING_PLACES", 44, "ai_trip.resolving_places")
        inventories = list(s["inventories"])
        curated = s.get("curated_web") or [[] for _ in dests]
        for i, rows in enumerate(curated):
            if not rows or dests[i].get("latitude") is None or dests[i].get("longitude") is None:
                continue
            resolved = await java.resolve_candidates(dests[i], rows)
            by_id = {str(row.get("candidateId")): row for row in resolved if isinstance(row, dict) and row.get("candidateId")}
            enriched: list[dict] = []
            dropped = 0
            for raw in rows:
                result = by_id.get(str(raw.get("candidateId")))
                if result and result.get("resolutionStatus") == "OUT_OF_AREA":
                    # Resolved into another tourist area (Hoi An for a Da Nang trip): not this destination.
                    dropped += 1
                    continue
                if result:
                    # Keep the Web rationale/citations from Python; trust only identity/location
                    # fields returned by Java's exact DB/Goong resolver.
                    row = {**raw, **result, "sourceUrls": raw.get("sourceUrls") or [],
                           "sourceTitles": raw.get("sourceTitles") or [], "why": raw.get("why") or ""}
                    enriched.append(normalize(row, source="web"))
                else:
                    enriched.append(raw)
            # Resolved candidates go first so their cited context is retained when they equal a
            # catalogue place already returned by `retrieve`.
            inventories[i] = merge(enriched, inventories[i])
            logger.info("resolve %s: %d candidates, %d outside the destination area", dests[i].get("name"),
                        len(enriched), dropped)
        return {"inventories": inventories}

    async def plan(s: State):
        ai_log.require_credit()
        await java.event("DEEP_SELECT", 50, "ai_trip.deep_select")
        cfg = s.get("cfg") or {}
        max_chars = int(cfg.get(KEY_DESCRIPTION_MAX_CHARS) or DEFAULT_DESCRIPTION_MAX_CHARS)

        async def ask(i: int) -> Any:
            d, rows, dates = dests[i], s["inventories"][i], dest_dates[i]
            if not dates or not rows:
                return None
            chars = description_chars(max_chars, len(dates))
            day_numbers = [_day_number(first_start, x) for x in dates]
            weekdays = [WEEKDAYS[x.weekday()] for x in dates]
            picked = set((s.get("selected") or [[]] * len(dests))[i])
            food, acts = shortlist(rows, pace, len(dates), preferred=picked)
            first_note = last_note = ""
            if i > 0:
                km = haversine_km(dests[i - 1], d)
                first_note = (f"arrival day after a ~{int(km / 55 * 60) + 30}-minute drive from {dests[i - 1].get('name')}: start around "
                              f"{(pace_start_minutes + int(km / 55 * 60) + 45) // 60:02d}:00" if km < 150
                              else f"arrival morning after an overnight leg from {dests[i - 1].get('name')} (arrive ~08:00): keep it light")
            if i + 1 < len(dests) and dest_dates[i + 1]:
                last_note = f"the traveller moves on to {dests[i + 1].get('name')} afterwards: keep the evening free after dinner"
            system = build_itinerary_prompt(req, locale, d.get("name") or req.get("cityName") or "", len(dates),
                                            day_numbers, weekdays, {**cfg, KEY_DESCRIPTION_MAX_CHARS: str(chars)},
                                            first_note, last_note)
            refs: dict[str, str] = {}

            def compact(group_rows: list[dict], prefix: str) -> list[dict]:
                out_rows = []
                for n, r in enumerate(group_rows, start=1):
                    refs[f"{prefix}{n}"] = row_key(r)
                    out_rows.append(compact_for_plan(r, weekdays, f"{prefix}{n}"))
                return out_rows

            payload = {
                "destination": d.get("name") or req.get("cityName") or "",
                "days": [{"dayNumber": n, "date": x.isoformat(), "weekday": w} for n, x, w in zip(day_numbers, dates, weekdays)],
                "food": compact(food, "f"),
                "activities": compact(acts, "a"),
            }
            # Output grows with the number of days (every stop has a description); a fixed cap cut
            # long trips off and sent them to the code-only fallback.
            max_tokens = plan_max_tokens(len(dates), chars)
            out = await model.json(system, payload, max_tokens=max_tokens,
                                   temperature=0.5, cache=False, operation="PLAN_ITINERARY",
                                   cache_key="ai-trip-plan", timeout=plan_timeout_seconds(len(dates)),
                                   reasoning_effort=PLAN_REASONING_EFFORT)
            if not _has_days(out):
                # One more try, with more room: a cut-off or malformed answer is not retried by the
                # provider layer, and the code-only fallback writes no guide at all, so a second
                # call costs less than a plan nobody can use.
                logger.warning("plan %s: unusable answer, asking once more", d.get("name"))
                ai_log.require_credit()
                out = await model.json(system, payload, max_tokens=min(64000, int(max_tokens * 1.5)),
                                       temperature=0.5, cache=False, operation="PLAN_ITINERARY_RETRY",
                                       cache_key="ai-trip-plan", timeout=plan_timeout_seconds(len(dates)),
                                       reasoning_effort=PLAN_REASONING_EFFORT)
            logger.info("plan %s: food=%d acts=%d days=%d llm=%s", d.get("name"), len(food), len(acts), len(dates), _has_days(out))
            return resolve_refs(out, refs)

        answers = await asyncio.gather(*(ask(i) for i in range(len(dests))))

        await java.event("BUILDING_ITINERARY", 78, "ai_trip.building_itinerary")
        items: list[dict] = []
        descriptions: list[str] = []
        used: set[str] = set()
        first_day_delay = 0
        for i, (d, rows, ai) in enumerate(zip(dests, s["inventories"], answers)):
            dates = dest_dates[i]
            if not dates:
                logger.warning("destination %s lost all its days to overlap resolution; skipping", d.get("name"))
                continue
            day_numbers = [_day_number(first_start, x) for x in dates]
            center = _destination_center(d, rows)
            first_start_min = pace_start_minutes + first_day_delay if first_day_delay else None
            try:
                dest_items, desc, notes = materialize(ai, rows, day_numbers, dates, pace, locale, used,
                                                      max_chars=description_chars(max_chars, len(dates)),
                                                      first_day_start=first_start_min)
                if desc:
                    descriptions.append(desc)
            except ValueError as e:
                logger.warning("AI itinerary unusable for %s (%s); using code-only fallback", d.get("name"), e)
                dest_items, _, notes = schedule_destination(rows, day_numbers, dates, pace, center, locale, used,
                                                            first_day_delay=first_day_delay)
                # No LLM wording in the fallback: use the place's own blurb, else nothing (a stock
                # line such as "fits the day's pace" told the traveller nothing).
                blurbs = {row_key(r): (r.get("description") or "") for r in rows}
                for it in dest_items:
                    if it["type"] == "TRANSPORT":
                        continue
                    text = it.get("description") or blurbs.get(it.get("_placeKey")) or ""
                    it["description"] = text[:max_chars] or None
            for n in notes:
                logger.info("itinerary %s: %s", d.get("name"), n)
            dest_items = append_missing_social_items(
                dest_items,
                rows,
                day_numbers,
                dates,
                pace,
                locale,
                max_chars=max_chars,
            )
            apply_social_texts(dest_items, rows)
            add_time_estimates(dest_items, locale)
            items += dest_items
            first_day_delay = 0
            nxt = next((j for j in range(i + 1, len(dests)) if dest_dates[j]), None)
            if nxt is not None:
                km = haversine_km(d, dests[nxt])
                arrive_day = _day_number(first_start, dest_dates[nxt][0])
                last_day = day_numbers[-1]
                last_end = max((int(it["endTime"][:2]) * 60 + int(it["endTime"][3:5]) for it in dest_items
                                if it["dayNumber"] == last_day and not it.get("endDayNumber")), default=20 * 60)
                if km < 150:
                    minutes = int(km / 55 * 60) + 30
                    items.append(intercity_transport(d, dests[nxt], arrive_day, pace_start_minutes, locale,
                                                     same_day=True, minutes=minutes))
                    first_day_delay = minutes + 15
                else:
                    items.append(intercity_transport(d, dests[nxt], last_day, last_end, locale, arrival_day=arrive_day))
        social_context = req.get("socialContext") if isinstance(req.get("socialContext"), dict) else {}
        description = (social_trip_text(social_context)
                       or "\n\n".join(dict.fromkeys(descriptions)).strip()[:1500]
                       or FALLBACK_DESC[locale])
        return {"items": items, "description": description}

    async def verify(s: State):
        await java.event("VERIFYING", 88, "ai_trip.verifying")
        violations = check(s["items"], pace, total_days)   # log only — the AI's plan is not rewritten here
        for v in violations:
            logger.warning("verify: %s", v)
        return {"violations": violations}

    async def commit(s: State):
        await java.event("SAVING", 94, "ai_trip.saving")
        items = strip_internal(finalize(s["items"], total_days))
        if not any(i["type"] != "TRANSPORT" for i in items):
            raise RuntimeError("No places available for this destination")
        # A country split into cities is saved as those cities, so the trip map is not centred
        # on the country's centre point.
        stays = None
        if any(d.get("countryLocationImageId") for d in dests):
            stays = [{"name": d.get("name"), "locationImageId": d.get("locationImageId"),
                      "latitude": d["latitude"], "longitude": d["longitude"],
                      "startDate": d["startDate"], "endDate": d["endDate"]} for d in dests]
        await java.commit(items, s["description"], stays)
        return s

    graph = StateGraph(State)
    for name, fn in [("validate", validate), ("retrieve", retrieve), ("select_candidates", select_candidates),
                     ("web_research", web_research), ("curate_web", curate_web), ("resolve_places", resolve_places),
                     ("plan", plan), ("verify", verify), ("commit", commit)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "validate")
    graph.add_edge("validate", "retrieve")
    # Selection and research both need only the catalogue, so they run side by side: the
    # selection call is off the critical path whenever research runs at all.
    graph.add_edge("retrieve", "select_candidates")
    graph.add_edge("retrieve", "web_research")
    graph.add_edge(["select_candidates", "web_research"], "curate_web")
    for a, b in [("curate_web", "resolve_places"), ("resolve_places", "plan"), ("plan", "verify"),
                 ("verify", "commit")]:
        graph.add_edge(a, b)
    graph.add_edge("commit", END)
    return graph.compile()


async def run_job(job: dict[str, Any], token: str) -> None:
    java = JavaClient(job, token)
    binding = ai_log.bind(java.ai_call)
    try:
        graph = await build_workflow(job, token)
        await graph.ainvoke({"job": job})
    except Exception as exc:
        logger.exception("job %s failed", job.get("jobId"))
        try:
            await java.event("FAILED", 0, "ai_trip.failed", "FAILED", str(exc)[:1000])
        except Exception as report_err:
            logger.error("could not report failure: %s", report_err)
        raise
    finally:
        ai_log.unbind(binding)
