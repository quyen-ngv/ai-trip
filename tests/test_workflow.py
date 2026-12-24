"""End-to-end run of the graph against a fake Java backend and a fake LLM."""
import json
import pytest
from app import workflow
from app.prompts import build_itinerary_prompt, preferences_block

CENTER = (21.0285, 105.8542)


def java_row(i, group, **kw):
    base = {"id": f"00000000-0000-4000-8000-{i:012d}", "googlePlaceId": f"g{i}", "title": f"Quán {i}" if group == "FOOD_AND_DRINK" else f"Điểm {i}",
            "address": f"{i} Phố Cổ", "latitude": CENTER[0] + (i % 5) * 0.003, "longitude": CENTER[1] + ((i // 5) % 5) * 0.003,
            "placeGroup": group, "category": "Restaurant" if group == "FOOD_AND_DRINK" else "Museum",
            "reviewCount": 500 + i, "reviewRating": 4.2, "score": 7.0, "distanceKm": 1.0, "menuHighlights": ["Phở bò"] if group == "FOOD_AND_DRINK" else []}
    base.update(kw)
    return base


class FakeJava:
    def __init__(self):
        self.events, self.committed = [], None

    async def event(self, stage, progress, key, status="RUNNING", error=None, params=None):
        self.events.append((stage, progress, status))

    async def config(self):
        return {}

    async def candidates(self, d, groups, limit):
        g = groups[0]
        # The job asks for the legacy CULTURE_AND_HERITAGE group; the worker folds it into ATTRACTIONS.
        n = 14 if g == "FOOD_AND_DRINK" else 8 if g == "ATTRACTIONS" else 0
        return [java_row(i + (0 if g == "FOOD_AND_DRINK" else 100), g) for i in range(n)]

    async def trending(self, d, groups):
        return []

    async def commit(self, items, description, destinations=None):
        self.committed = (items, description)
        self.committed_destinations = destinations
        return {"tripId": "t"}


class FakeLLM:
    def __init__(self):
        self.calls = []

    async def json(self, system, payload, **kw):
        self.calls.append((system, payload))
        if "COMPLETE itinerary" in system:
            food = [p["id"] for p in payload["food"]]
            acts = [p["id"] for p in payload["activities"]]
            days = []
            for k, d in enumerate(payload["days"]):
                f, a = food[3 * k:3 * k + 3], acts[2 * k:2 * k + 2]
                if len(f) < 3 or len(a) < 2:
                    break
                days.append({"dayNumber": d["dayNumber"], "theme": "Phố cổ", "stops": [
                    {"placeId": f[0], "start": "07:30", "end": "08:15", "description": "Ghé ăn sáng phở bò nóng."},
                    {"placeId": a[0], "start": "08:45", "end": "10:15", "description": "Ghé tham quan di tích."},
                    {"placeId": f[1], "start": "12:00", "end": "13:00", "description": "Ghé ăn trưa bún chả."},
                    {"rest": "hotel", "start": "13:30", "end": "15:00", "description": "Nghỉ trưa tránh nắng."},
                    {"placeId": a[1], "start": "15:30", "end": "17:00", "description": "Ghé bảo tàng buổi chiều."},
                    {"placeId": f[2], "start": "18:30", "end": "19:45", "description": "Ghé ăn tối đặc sản."},
                ]})
            return {"tripDescription": "Hai ngày quanh phố cổ.", "days": days}
        return None


class NoopWebResearcher:
    """Keeps graph tests focused on the pipeline rather than a configured external browser."""

    def __init__(self, **kwargs):
        self.enabled = True

    async def research_destination(self, destination, needs, known, timeout=None):
        return []


JOB = {"jobId": "j", "attemptId": "a", "locale": "vi", "callbackBaseUrl": "http://java",
       "request": {"tripName": "Hà Nội", "cityName": "Hà Nội", "placeGroups": ["CULTURE_AND_HERITAGE"], "pace": "BALANCED",
                   "discoveryStyle": "HIDDEN_GEMS", "groupComposition": "Couple (2 adults)", "dietaryRestrictions": ["no_pork"],
                   "mobilityConsiderations": ["Elderly-friendly"], "preferenceText": "muốn ăn phở",
                   "destinations": [{"name": "Hà Nội", "latitude": CENTER[0], "longitude": CENTER[1], "startDate": "2026-09-10", "endDate": "2026-09-11"}]}}


@pytest.mark.asyncio
async def test_graph_end_to_end(monkeypatch):
    fake_java, fake_llm = FakeJava(), FakeLLM()
    monkeypatch.setattr(workflow, "JavaClient", lambda job, token: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", lambda *a, **k: fake_llm)
    monkeypatch.setattr(workflow, "WebResearcher", NoopWebResearcher)
    graph = await workflow.build_workflow(JOB, "tok")
    await graph.ainvoke({"job": JOB})

    items, description = fake_java.committed
    assert description == "Hai ngày quanh phố cổ."
    visits = [i for i in items if i["type"] == "PLACE_VISIT"]
    assert {i["dayNumber"] for i in visits} == {1, 2}
    assert all(i["placeId"] and i["name"].startswith(("Quán", "Điểm")) for i in visits)   # DB titles, valid ids
    # time-to-spend estimate first, then the planner's guide
    assert all(i["description"].startswith("⏱ Nên dành") for i in visits)
    assert all(i["description"].split("\n", 1)[1].startswith("Ghé") for i in visits)  # notes keyed by placeId landed
    assert not any(i["type"] == "TRANSPORT" for i in items)  # all stops within ~2 km: no in-city transport rows
    assert all(not any(k.startswith("_") for k in i) for i in items)
    # Java validateItems: sortOrder sequential, no overlap per day
    assert [i["sortOrder"] for i in items] == list(range(len(items)))
    for d in (1, 2):
        day = [i for i in items if i["dayNumber"] == d]
        for a, b in zip(day, day[1:]):
            assert b["startTime"] >= a["endTime"]
    # exactly one LLM call for one destination, carrying the preferences that used to be lost
    assert len(fake_llm.calls) == 1
    system = fake_llm.calls[0][0]
    for needle in ("HIDDEN_GEMS", "Couple", "Elderly-friendly", "no_pork", "muốn ăn phở", "Vietnamese", "Hà Nội"):
        assert needle.lower() in system.lower(), needle
    payload = fake_llm.calls[0][1]
    assert all(p["title"] for p in payload["food"]) and all(p.get("address") for p in payload["food"])
    # dishes now reach the planner (the food-lover rule names them); distance and group stay out
    assert not any("km" in p or "group" in p for p in payload["food"])
    assert all(isinstance(p.get("menu", []), list) and len(p.get("menu", [])) <= 10 for p in payload["food"])
    rest = [i for i in items if i["name"] == "Nghỉ ngơi tại khách sạn"]
    assert rest and rest[0]["type"] == "ACTIVITY"
    assert fake_java.events[-1][0] == "SAVING"


class RecordingResearcher:
    calls: list = []

    def __init__(self, **kwargs):
        self.enabled = True

    async def research_destination(self, destination, needs, known, timeout=None):
        self.calls.append((destination["name"], needs))
        return []


async def dense_candidates(destination, groups, limit):
    group = groups[0]
    return [java_row(i + (0 if group == "FOOD_AND_DRINK" else 100), group) for i in range(30)]


@pytest.mark.asyncio
async def test_graph_skips_web_research_when_catalogue_is_sufficient(monkeypatch):
    RecordingResearcher.calls = []
    fake_java, fake_llm = FakeJava(), FakeLLM()
    fake_java.candidates = dense_candidates
    monkeypatch.setattr(workflow, "JavaClient", lambda job, token: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", lambda *args, **kwargs: fake_llm)
    monkeypatch.setattr(workflow, "WebResearcher", RecordingResearcher)

    graph = await workflow.build_workflow(JOB, "tok")
    await graph.ainvoke({"job": JOB})

    assert RecordingResearcher.calls == []
    assert fake_java.committed is not None


@pytest.mark.asyncio
async def test_graph_researches_only_the_short_group(monkeypatch):
    RecordingResearcher.calls = []
    fake_java, fake_llm = FakeJava(), FakeLLM()      # 14 food, 8 sights for 2 BALANCED days
    monkeypatch.setattr(workflow, "JavaClient", lambda job, token: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", lambda *args, **kwargs: fake_llm)
    monkeypatch.setattr(workflow, "WebResearcher", RecordingResearcher)

    graph = await workflow.build_workflow(JOB, "tok")
    await graph.ainvoke({"job": JOB})

    # food covers 6 meals × 2; sights need ceil(3×2×2.5)=15, 8 present → 7 short
    assert RecordingResearcher.calls == [("Hà Nội", {"ATTRACTIONS": 7})]


@pytest.mark.asyncio
async def test_cheap_selection_ranks_the_planner_shortlist(monkeypatch):
    """With a catalogue bigger than the shortlist, the cheap model picks by fit and its picks
    lead the planner payload; everything else is the quality-ranked remainder."""

    class SelectingLLM(FakeLLM):
        async def json(self, system, payload, **kw):
            if kw.get("operation") == "SELECT_CANDIDATES":
                self.calls.append((system, payload))
                assert "muốn ăn phở" in system and "no_pork" in system
                assert all(set(p) <= {"id", "title", "kinds", "category", "desc", "price", "tags", "menu", "rating", "reviews"}
                           for p in payload["food"] + payload["activities"])
                # pick the worst-rated rows on purpose: fit must beat rating
                return {"food": [p["id"] for p in payload["food"][-5:]],
                        "activities": [p["id"] for p in payload["activities"][-3:]]}
            return await super().json(system, payload, **kw)

    fake_java, fake_llm = FakeJava(), SelectingLLM()

    async def graded(destination, groups, limit):
        rows = await dense_candidates(destination, groups, limit)
        for n, r in enumerate(rows):
            r["reviewRating"], r["reviewCount"] = 5.0 - n * 0.1, 3000 - n * 50
        return rows

    fake_java.candidates = graded
    monkeypatch.setattr(workflow, "JavaClient", lambda job, token: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", lambda *args, **kwargs: fake_llm)
    monkeypatch.setattr(workflow, "WebResearcher", NoopWebResearcher)

    graph = await workflow.build_workflow(JOB, "tok")
    await graph.ainvoke({"job": JOB})

    select_call, plan_call = fake_llm.calls
    picked_food = {p["title"] for p in select_call[1]["food"][-5:]}
    picked_acts = {p["title"] for p in select_call[1]["activities"][-3:]}
    plan_food = [p["title"] for p in plan_call[1]["food"]]
    plan_acts = [p["title"] for p in plan_call[1]["activities"]]
    assert set(plan_food[:5]) == picked_food
    assert set(plan_acts[:3]) == picked_acts
    assert len(plan_food) == 18 and len(plan_acts) == 18          # caps unchanged: 3×6 meals, 3×6 stops


@pytest.mark.asyncio
async def test_web_research_binds_only_the_cheap_model(monkeypatch):
    fake_java, fake_llm = FakeJava(), FakeLLM()
    prefixes = []

    def models(*args, **kwargs):
        prefixes.append(args)
        return fake_llm

    monkeypatch.setattr(workflow, "JavaClient", lambda job, token: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", models)
    monkeypatch.setattr(workflow, "WebResearcher", NoopWebResearcher)
    await workflow.build_workflow(JOB, "tok")

    assert sorted(prefixes) == sorted([("QUALITY_LLM", "CHEAP_LLM"), ("CHEAP_LLM",)])


def test_research_input_uses_city_name_or_coordinates_when_destination_name_is_blank():
    first = workflow._research_destination_input(
        {"latitude": 21.0285, "longitude": 105.8542},
        fallback_name="Hà Nội",
    )
    later = workflow._research_destination_input({"latitude": 16.0544, "longitude": 108.2022})
    assert first["name"] == "Hà Nội"
    assert later["name"] == "16.05440,108.20220"


def test_resolve_dest_dates_gives_handover_day_to_arriving_destination():
    from app.workflow import _resolve_dest_dates, _validate_destinations
    dests = [
        {"name": "Hà Nội", "startDate": "2026-09-10", "endDate": "2026-09-12"},
        {"name": "Đà Nẵng", "startDate": "2026-09-12", "endDate": "2026-09-14"},  # shares 12th
    ]
    _validate_destinations(dests)
    dd = _resolve_dest_dates(dests)
    assert [x.isoformat() for x in dd[0]] == ["2026-09-10", "2026-09-11"]
    assert [x.isoformat() for x in dd[1]] == ["2026-09-12", "2026-09-13", "2026-09-14"]
    # a 1-day destination keeps its only day; the later one is trimmed instead
    dd2 = _resolve_dest_dates([
        {"startDate": "2026-09-10", "endDate": "2026-09-10"},
        {"startDate": "2026-09-10", "endDate": "2026-09-11"},
    ])
    assert [x.isoformat() for x in dd2[0]] == ["2026-09-10"]
    assert [x.isoformat() for x in dd2[1]] == ["2026-09-11"]
    import pytest as _pytest
    with _pytest.raises(RuntimeError):
        _validate_destinations([{"name": "x", "startDate": "2026-09-12", "endDate": "2026-09-10"}])


@pytest.mark.asyncio
async def test_multi_destination_long_hop(monkeypatch):
    job = {**JOB, "request": {**JOB["request"], "destinations": [
        {"name": "Hà Nội", "latitude": CENTER[0], "longitude": CENTER[1], "startDate": "2026-09-10", "endDate": "2026-09-11"},
        {"name": "Đà Nẵng", "latitude": 16.05, "longitude": 108.20, "startDate": "2026-09-12", "endDate": "2026-09-13"},
    ]}}
    fake_java, fake_llm = FakeJava(), FakeLLM()
    monkeypatch.setattr(workflow, "JavaClient", lambda j, t: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", lambda *a, **k: fake_llm)
    monkeypatch.setattr(workflow, "WebResearcher", NoopWebResearcher)
    graph = await workflow.build_workflow(job, "tok")
    await graph.ainvoke({"job": job})
    items, _ = fake_java.committed
    inter = [i for i in items if i["type"] == "TRANSPORT" and i.get("endDayNumber")]
    assert inter and inter[0]["endDayNumber"] == 3 and inter[0]["transportMode"] in {"PLANE", "TRAIN"}
    visits = [i for i in items if i["type"] == "PLACE_VISIT"]
    assert {i["dayNumber"] for i in visits} == {1, 2, 3, 4}
    for d in (1, 2, 3, 4):  # exactly one of each meal per day, never doubled by the handover logic
        slots = [i["_slot"] if "_slot" in i else None for i in visits if i["dayNumber"] == d]
        # _slot is stripped before commit; recount via names being unique instead
        names = [i["name"] for i in visits if i["dayNumber"] == d]
        assert len(names) == len(set(names))
    keys = [i["placeId"] for i in visits]
    assert len(keys) == len(set(keys))  # no place reused across the two provinces


def test_prompt_contains_rules_and_preferences():
    req = JOB["request"]
    p = build_itinerary_prompt(req, "vi", "Đà Nẵng", 2, [1, 2], ["Monday", "Tuesday"], {})
    assert "JSON" in p and "Kid-friendly" in p and "Street breakfast sells out" in p
    assert "## Local knowledge for this destination" not in p
    block = preferences_block({"groupComposition": "Family with children", "mobilityConsiderations": ["Kid-friendly"]}, "en")
    assert "Kid-friendly" in block and "Family with children" in block
    # config overrides the built-in rules
    p2 = build_itinerary_prompt(req, "en", "Huế", 1, [1], ["Monday"], {"PLAN_RULES": "MY CUSTOM RULES"})
    assert "MY CUSTOM RULES" in p2 and "Street breakfast sells out" not in p2


def test_shortlist_keeps_web_rows_when_catalogue_is_full():
    from app.candidates import normalize
    catalogue = [normalize(java_row(i, "FOOD_AND_DRINK")) for i in range(120)]
    catalogue += [normalize(java_row(1000 + i, "CULTURE_AND_HERITAGE")) for i in range(120)]
    web = [normalize({"candidateId": f"web:{i}", "title": f"Web {i}", "placeGroup": group,
                      "latitude": CENTER[0] if i % 2 else None, "longitude": CENTER[1] if i % 2 else None},
                     source="web")
           for i, group in enumerate(["FOOD_AND_DRINK"] * 12 + ["CULTURE_AND_HERITAGE"] * 12)]
    food, acts = workflow.shortlist(web + catalogue, "BALANCED", 3)
    assert len(food) == 27 and len(acts) == 27                      # caps unchanged
    web_food = [r for r in food if r["source"] == "web"]
    web_acts = [r for r in acts if r["source"] == "web"]
    assert len(web_food) == 6 and len(web_acts) == 9                # 1/4 of food, 1/3 of activities
    assert all(r["latitude"] is not None for r in web_food)         # located rows go first


def test_resolve_refs_maps_short_refs_back_to_row_keys():
    ai = {"days": [{"dayNumber": 1, "stops": [
        {"id": "f1", "start": "07:30", "end": "08:15"},
        {"placeId": "a2", "start": "09:00", "end": "10:00"},
        {"rest": "hotel", "start": "12:30", "end": "14:00"},
        {"id": "zz", "start": "15:00", "end": "16:00"},
    ]}]}
    stops = workflow.resolve_refs(ai, {"f1": "uuid-food", "a2": "web:abc"})["days"][0]["stops"]
    assert [s.get("candidateId") for s in stops] == ["uuid-food", "web:abc", None, None]


@pytest.mark.asyncio
async def test_plan_payload_uses_short_refs(monkeypatch):
    fake_java, fake_llm = FakeJava(), FakeLLM()
    monkeypatch.setattr(workflow, "JavaClient", lambda job, token: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", lambda *a, **k: fake_llm)
    monkeypatch.setattr(workflow, "WebResearcher", NoopWebResearcher)
    await (await workflow.build_workflow(JOB, "tok")).ainvoke({"job": JOB})
    system, payload = fake_llm.calls[0]
    refs = [p["id"] for p in payload["food"] + payload["activities"]]
    assert all(len(r) <= 4 for r in refs) and len(refs) == len(set(refs))
    assert not any("candidateId" in p or "placeId" in p or "sources" in p for p in payload["food"] + payload["activities"])
    # static rules come before the per-request profile so the prefix can be cached
    assert system.index("## Core planning rules") < system.index("## Traveller profile")


MY_REGIONS = [
    {"locationImageId": "00000000-0000-4000-8000-0000000000a1", "name": "Kuala Lumpur", "latitude": 3.139,
     "longitude": 101.6869, "coverageRadiusKm": 35, "priority": 85, "placeCount": 900},
    {"locationImageId": "00000000-0000-4000-8000-0000000000a2", "name": "Penang", "latitude": 5.37,
     "longitude": 100.27, "coverageRadiusKm": 25, "priority": 72, "placeCount": 600},
    {"locationImageId": "00000000-0000-4000-8000-0000000000a3", "name": "Kota Kinabalu", "latitude": 5.9804,
     "longitude": 116.0735, "coverageRadiusKm": 70, "priority": 60, "placeCount": 0},
]
MY_JOB = {**JOB, "request": {**JOB["request"], "tripName": "Malaysia", "cityName": "Malaysia",
                             "destinations": [{"name": "Malaysia", "latitude": 2.5, "longitude": 112.5,
                                               "locationImageId": "77b0f7db-9f3b-4a9e-97a3-070f058124ca",
                                               "startDate": "2026-12-01", "endDate": "2026-12-05"}]}}


class CountryJava(FakeJava):
    def __init__(self):
        super().__init__()
        self.searched = []

    async def country_regions(self, location_image_id):
        return MY_REGIONS if location_image_id == "77b0f7db-9f3b-4a9e-97a3-070f058124ca" else []

    async def candidates(self, d, groups, limit):
        self.searched.append((d["name"], d["latitude"], d["locationImageId"]))
        return await super().candidates(d, groups, limit)


class RouteLLM(FakeLLM):
    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    async def json(self, system, payload, **kw):
        if "You choose the cities" in system:
            self.calls.append((system, payload))
            return self.answer
        return await super().json(system, payload, **kw)


@pytest.mark.asyncio
async def test_country_destination_is_planned_city_by_city(monkeypatch):
    fake_java = CountryJava()
    fake_llm = RouteLLM({"stops": [{"id": "r1", "days": 3}, {"id": "r2", "days": 2}]})
    monkeypatch.setattr(workflow, "JavaClient", lambda job, token: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", lambda *a, **k: fake_llm)
    monkeypatch.setattr(workflow, "WebResearcher", NoopWebResearcher)
    graph = await workflow.build_workflow(MY_JOB, "tok")
    await graph.ainvoke({"job": MY_JOB})

    # the catalogue is searched around Kuala Lumpur and Penang, never the country's sea centre
    assert {(n, lat) for n, lat, _ in fake_java.searched} == {("Kuala Lumpur, Malaysia", 3.139), ("Penang, Malaysia", 5.37)}
    route_payload = fake_llm.calls[0][1]
    assert [r["places"] for r in route_payload] == [900, 600, 0]
    stays = fake_java.committed_destinations
    assert [(s["name"], s["startDate"], s["endDate"]) for s in stays] == [
        ("Kuala Lumpur, Malaysia", "2026-12-01", "2026-12-03"), ("Penang, Malaysia", "2026-12-04", "2026-12-05")]
    items, _ = fake_java.committed
    assert {i["dayNumber"] for i in items if i["type"] == "PLACE_VISIT"} >= {1, 4}


@pytest.mark.asyncio
async def test_country_route_falls_back_to_code_when_model_answer_is_unusable(monkeypatch):
    fake_java = CountryJava()
    fake_llm = RouteLLM({"stops": [{"id": "r1", "days": 9}]})   # days do not add up to 5
    monkeypatch.setattr(workflow, "JavaClient", lambda job, token: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", lambda *a, **k: fake_llm)
    monkeypatch.setattr(workflow, "WebResearcher", NoopWebResearcher)
    graph = await workflow.build_workflow(MY_JOB, "tok")
    await graph.ainvoke({"job": MY_JOB})

    # code route: 5 days -> 2 stays, the region with no catalogue place is never picked
    stays = fake_java.committed_destinations
    assert [(s["name"], s["startDate"], s["endDate"]) for s in stays] == [
        ("Kuala Lumpur, Malaysia", "2026-12-01", "2026-12-03"), ("Penang, Malaysia", "2026-12-04", "2026-12-05")]


@pytest.mark.asyncio
async def test_a_city_destination_is_not_split(monkeypatch):
    fake_java = CountryJava()
    fake_llm = RouteLLM(None)
    monkeypatch.setattr(workflow, "JavaClient", lambda job, token: fake_java)
    monkeypatch.setattr(workflow, "CachedModel", lambda *a, **k: fake_llm)
    monkeypatch.setattr(workflow, "WebResearcher", NoopWebResearcher)
    job = {**JOB, "request": {**JOB["request"], "destinations": [
        {**JOB["request"]["destinations"][0], "locationImageId": "00000000-0000-4000-8000-0000000000ff"}]}}
    graph = await workflow.build_workflow(job, "tok")
    await graph.ainvoke({"job": job})
    assert fake_java.committed_destinations is None
    assert {n for n, _, _ in fake_java.searched} == {"Hà Nội"}
