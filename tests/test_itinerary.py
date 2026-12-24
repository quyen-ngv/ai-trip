"""The AI owns the plan; these lock in what the safety net must still guarantee."""
from datetime import date
from app.candidates import normalize
from app.itinerary import append_missing_social_items, apply_social_texts, materialize, social_trip_text
from app.validators import finalize, strip_internal

C = (16.0544, 108.2022)


def row(i, group, **kw):
    base = {"id": f"00000000-0000-4000-8000-{i:012d}", "googlePlaceId": f"g{i}",
            "title": f"Quán {i}" if group == "FOOD_AND_DRINK" else f"Điểm {i}",
            "address": f"{i} Trần Phú", "latitude": C[0] + (i % 5) * 0.003, "longitude": C[1] + ((i // 5) % 5) * 0.003,
            "placeGroup": group, "category": "Restaurant" if group == "FOOD_AND_DRINK" else "Museum",
            "reviewRating": 4.3, "reviewCount": 800}
    base.update(kw)
    return normalize(base)


ROWS = [row(i, "FOOD_AND_DRINK") for i in range(8)] + [row(20 + i, "CULTURE_AND_HERITAGE") for i in range(6)]
IDS = {r["title"]: r["id"] for r in ROWS}


def run(stops, **kw):
    ai = {"tripDescription": "Hai câu ngắn gọn.", "days": [{"dayNumber": 1, "theme": "Trung tâm", "stops": stops}]}
    return materialize(ai, ROWS, [1], [date(2026, 9, 8)], "BALANCED", "vi", set(), **kw)


def test_ai_plan_is_respected_verbatim():
    items, desc, _ = run([
        {"placeId": IDS["Quán 0"], "start": "07:15", "end": "08:00", "description": "Ăn sáng bún bò nóng."},
        {"placeId": IDS["Điểm 20"], "start": "08:30", "end": "10:00", "description": "Tham quan bảo tàng."},
        {"placeId": IDS["Quán 1"], "start": "12:00", "end": "13:00", "description": "Ăn trưa hải sản."},
        {"placeId": IDS["Quán 2"], "start": "18:30", "end": "19:30", "description": "Ăn tối đặc sản."},
    ])
    visits = [i for i in items if i["type"] == "PLACE_VISIT"]
    assert [i["startTime"] for i in visits] == ["07:15:00", "08:30:00", "12:00:00", "18:30:00"]  # AI times kept
    assert [i["name"] for i in visits] == ["Quán 0", "Điểm 20", "Quán 1", "Quán 2"]              # AI order kept
    assert visits[0]["description"] == "Ăn sáng bún bò nóng."                                    # AI wording kept
    assert desc == "Hai câu ngắn gọn."


def test_missing_breakfast_is_added():
    items, _, notes = run([
        {"placeId": IDS["Quán 1"], "start": "12:00", "end": "13:00", "description": "Trưa."},
        {"placeId": IDS["Quán 2"], "start": "18:30", "end": "19:30", "description": "Tối."},
    ])
    slots = [i["_slot"] for i in items]
    assert "BREAKFAST" in slots and any("added missing breakfast" in n for n in notes)
    breakfast = next(i for i in items if i["_slot"] == "BREAKFAST")
    assert breakfast["startTime"] < "10:30:00"


def test_overlaps_pushed_and_unknown_or_duplicate_ids_dropped():
    items, _, notes = run([
        {"placeId": IDS["Quán 0"], "start": "07:30", "end": "08:30", "description": "Sáng."},
        {"placeId": IDS["Điểm 20"], "start": "08:00", "end": "09:30", "description": "Chồng giờ."},
        {"placeId": "does-not-exist", "start": "10:00", "end": "11:00", "description": "Ma."},
        {"placeId": IDS["Quán 0"], "start": "11:00", "end": "12:00", "description": "Trùng."},
        {"placeId": IDS["Quán 1"], "start": "12:00", "end": "13:00", "description": "Trưa."},
        {"placeId": IDS["Quán 2"], "start": "18:30", "end": "19:30", "description": "Tối."},
    ])
    day = [i for i in items if i["dayNumber"] == 1]
    for a, b in zip(day, day[1:]):
        assert b["startTime"] >= a["endTime"]                       # no overlap survives
    assert any("unknown id" in n for n in notes) and any("already used" in n for n in notes)
    names = [i["name"] for i in items if i["type"] == "PLACE_VISIT"]
    assert len(names) == len(set(names))


def test_rest_block_and_description_cap():
    long_desc = "x" * 400
    items, _, _ = run([
        {"placeId": IDS["Quán 0"], "start": "07:30", "end": "08:30", "description": long_desc},
        {"rest": "walk", "start": "09:00", "end": "10:00", "description": "Đi dạo bờ sông."},
        {"placeId": IDS["Quán 1"], "start": "12:00", "end": "13:00", "description": "Trưa."},
        {"placeId": IDS["Quán 2"], "start": "18:30", "end": "19:30", "description": "Tối."},
    ], max_chars=200)
    assert len(items[0]["description"]) == 200
    rest = next(i for i in items if i["name"].startswith("Đi dạo"))
    assert rest["type"] == "ACTIVITY" and "placeId" not in rest and "notes" not in rest


def test_bad_json_raises_so_caller_can_fall_back():
    import pytest
    with pytest.raises(ValueError):
        materialize({"nope": 1}, ROWS, [1], [date(2026, 9, 8)], "BALANCED", "vi", set())
    with pytest.raises(ValueError):
        materialize(None, ROWS, [1], [date(2026, 9, 8)], "BALANCED", "vi", set())


def test_social_options_with_one_resolved_place_stay_as_two_activities():
    shared_id = "00000000-0000-4000-8000-000000009999"
    options = [
        normalize({
            "id": shared_id, "googlePlaceId": "same", "candidateRef": "social-0001",
            "socialJobId": "social-job", "socialSequence": 1, "title": "Option A",
            "address": "A", "latitude": C[0], "longitude": C[1],
            "placeGroup": "FOOD_AND_DRINK", "category": "Restaurant",
            "optionGroupId": "lunch", "optionIndex": 1, "relation": "OPTION",
            "resolutionStatus": "RESOLVED",
        }, source="social"),
        normalize({
            "id": shared_id, "googlePlaceId": "same", "candidateRef": "social-0002",
            "socialJobId": "social-job", "socialSequence": 2, "title": "Option B",
            "address": "B", "latitude": C[0], "longitude": C[1],
            "placeGroup": "FOOD_AND_DRINK", "category": "Restaurant",
            "optionGroupId": "lunch", "optionIndex": 2, "relation": "OPTION",
            "resolutionStatus": "RESOLVED",
        }, source="social"),
    ]
    ai = {"days": [{"dayNumber": 1, "stops": [
        {"candidateId": "social-0001", "start": "12:00", "end": "13:00"},
        {"candidateId": "social-0002", "start": "12:00", "end": "13:00"},
    ]}]}

    items, _, _ = materialize(ai, options, [1], [date(2026, 9, 8)], "BALANCED", "en", set(), fill_missing_meals=False)

    assert [item["sourceSocialCandidateRef"] for item in items] == ["social-0001", "social-0002"]
    assert [item["startTime"] for item in items] == ["12:00:00", "12:00:00"]
    assert [item["optionIndex"] for item in items] == [1, 2]


def test_missing_social_rows_are_appended_and_unresolved_rows_are_activities():
    rows = [
        normalize({
            "id": None, "candidateRef": "social-0001", "socialJobId": "job", "socialSequence": 1,
            "title": "Named but unresolved", "address": "Video address", "placeGroup": "OTHER",
            "optionGroupId": "meal", "optionIndex": 1, "relation": "OPTION",
            "resolutionStatus": "UNRESOLVED",
        }, source="social"),
        normalize({
            "id": None, "candidateRef": "social-0002", "socialJobId": "job", "socialSequence": 2,
            "title": "Second option", "address": "Video address", "placeGroup": "OTHER",
            "optionGroupId": "meal", "optionIndex": 2, "relation": "OPTION",
            "resolutionStatus": "UNRESOLVED",
        }, source="social"),
    ]

    items = append_missing_social_items([], rows, [1], [date(2026, 9, 8)], "BALANCED", "en")

    assert [item["sourceSocialCandidateRef"] for item in items] == ["social-0001", "social-0002"]
    assert all(item["type"] == "ACTIVITY" for item in items)
    assert items[0]["startTime"] == items[1]["startTime"]
    assert items[0]["endTime"] == items[1]["endTime"]


def test_missing_social_row_is_inserted_between_existing_video_points():
    rows = [
        normalize({
            "id": None, "candidateRef": "social-0001", "socialJobId": "job", "socialSequence": 1,
            "title": "Point one", "placeGroup": "OTHER", "resolutionStatus": "UNRESOLVED",
        }, source="social"),
        normalize({
            "id": None, "candidateRef": "social-0002", "socialJobId": "job", "socialSequence": 2,
            "title": "Point two", "placeGroup": "OTHER", "resolutionStatus": "UNRESOLVED",
        }, source="social"),
        normalize({
            "id": None, "candidateRef": "social-0003", "socialJobId": "job", "socialSequence": 3,
            "title": "Point three", "placeGroup": "OTHER", "resolutionStatus": "UNRESOLVED",
        }, source="social"),
    ]
    existing = []
    for row_value, start in ((rows[0], "08:00"), (rows[2], "10:00")):
        existing.append({
            "type": "ACTIVITY", "name": row_value["title"], "dayNumber": 1,
            "startTime": f"{start}:00", "endTime": f"{int(start[:2]) + 1:02d}:00:00",
            "sourceSocialCandidateRef": row_value["candidateId"],
            "_socialSequence": row_value["socialSequence"],
        })

    result = append_missing_social_items(
        existing, rows, [1], [date(2026, 9, 8)], "BALANCED", "en"
    )

    assert [item["sourceSocialCandidateRef"] for item in result] == [
        "social-0001", "social-0002", "social-0003"
    ]


def test_finalize_retains_social_points_that_do_not_fit_the_selected_duration():
    items = [
        {
            "type": "ACTIVITY", "name": f"Point {index}", "dayNumber": 1,
            "startTime": "23:00:00", "endTime": "23:59:00",
            "sourceSocialCandidateRef": f"social-{index:04d}", "_socialSequence": index,
        }
        for index in range(1, 8)
    ]

    out = strip_internal(finalize(items, 1))

    assert len(out) == len(items)
    assert [item["name"] for item in out] == [item["name"] for item in items]
    assert out[0]["startTime"] == "23:00:00"
    assert "startTime" not in out[-1] and "endTime" not in out[-1]


def test_finalize_repairs_social_day_inversion_and_keeps_options_together():
    items = [
        {
            "type": "ACTIVITY", "name": "Point two", "dayNumber": 1,
            "startTime": "12:00:00", "endTime": "13:00:00",
            "sourceSocialCandidateRef": "social-2", "_socialSequence": 2,
            "optionGroupId": "lunch", "optionIndex": 2,
        },
        {
            "type": "ACTIVITY", "name": "Point one", "dayNumber": 2,
            "startTime": "12:00:00", "endTime": "13:00:00",
            "sourceSocialCandidateRef": "social-1", "_socialSequence": 1,
            "optionGroupId": "lunch", "optionIndex": 1,
        },
    ]

    out = strip_internal(finalize(items, 2))

    assert [item["name"] for item in out] == ["Point one", "Point two"]
    assert [item["dayNumber"] for item in out] == [2, 2]
    assert [item["startTime"] for item in out] == ["12:00:00", "12:00:00"]


def _social_row(ref, description="", tips=None, sequence=1):
    return normalize({
        "id": None, "candidateRef": ref, "socialJobId": "job", "socialSequence": sequence,
        "title": f"Stop {ref}", "placeGroup": "OTHER", "resolutionStatus": "RESOLVED",
        "description": description, "tips": tips or [],
    }, source="social")


def test_video_stops_use_the_extracted_guidance_and_tips_not_the_planner_line():
    long_text = "Đến trước 6 giờ sáng để kịp biển mây. " * 12
    row = _social_row("s1", long_text, ["Mang áo khoác", "Vé vào cổng miễn phí"])
    items = [{"sourceSocialCandidateRef": "s1", "description": "Planner one-liner."},
             {"description": "Breakfast near the hotel."}]

    apply_social_texts(items, [row])

    assert items[0]["description"].startswith("Đến trước 6 giờ sáng")
    assert len(items[0]["description"]) > 300  # not cut to the planner's 200-character cap
    assert items[0]["description"].endswith("• Mang áo khoác\n• Vé vào cổng miễn phí")
    assert items[1]["description"] == "Breakfast near the hotel."


def test_video_stop_without_extracted_text_keeps_the_planner_line():
    items = [{"sourceSocialCandidateRef": "s1", "description": "Planner one-liner."}]
    apply_social_texts(items, [_social_row("s1")])
    assert items[0]["description"] == "Planner one-liner."


def test_appended_video_stop_never_talks_about_the_video():
    items = append_missing_social_items([], [_social_row("s1")], [1], [date(2026, 9, 8)], "BALANCED", "vi")
    assert "video" not in items[0]["description"].lower()


def test_trip_text_is_the_extracted_overview_then_its_advice():
    text = social_trip_text({
        "tripDescription": "Hai ngày thong thả giữa đồi chè và quán cà phê.",
        "generalGuidance": ["Thuê xe máy để đi lại", "Mang áo ấm buổi tối"],
    })
    assert text == ("Hai ngày thong thả giữa đồi chè và quán cà phê.\n"
                    "• Thuê xe máy để đi lại\n• Mang áo ấm buổi tối")
    assert social_trip_text({}) == ""


def test_stay_estimates_are_parsed_and_labelled():
    from app.itinerary import add_time_estimates, fit_text, parse_stay, stay_label
    assert parse_stay([45, 60]) == (45, 60) and parse_stay(90) == (90, 90) and parse_stay("60-90 min") == (60, 90)
    assert parse_stay("lâu") is None and parse_stay([0, 30]) is None and parse_stay([60, 900]) is None
    assert stay_label(45, 60, "vi") == "⏱ Nên dành 45–60 phút"
    assert stay_label(90, 120, "vi") == "⏱ Nên dành 1,5–2 giờ"
    assert stay_label(45, 90, "en") == "⏱ Plan for 45 min–1.5 h"
    items = [{"type": "PLACE_VISIT", "startTime": "08:00:00", "endTime": "09:00:00", "description": "Xem.", "_stay": (60, 90)},
             {"type": "ACTIVITY", "startTime": "12:00:00", "endTime": "14:00:00", "description": "Nghỉ.", "_rest": True},
             {"type": "TRANSPORT", "startTime": "10:00:00", "endTime": "10:20:00"},
             {"type": "PLACE_VISIT", "startTime": "18:00:00", "endTime": "18:45:00", "description": None}]
    add_time_estimates(items, "vi")
    assert items[0]["description"] == "⏱ Nên dành 1–1,5 giờ\nXem."
    assert items[1]["description"] == "Nghỉ." and "description" not in items[2]
    assert items[3]["description"] == "⏱ Nên dành 45 phút"
    assert fit_text("Câu đầu tiên khá là dài. Câu hai rất dài " + "x" * 50, 30) == "Câu đầu tiên khá là dài."
    cut = fit_text("Một câu rất dài không có dấu chấm nào cả cho tới tận cuối", 30)
    assert cut.endswith("…") and len(cut) <= 30 and not cut[:-1].endswith(" ")


def test_planner_stay_reaches_the_item():
    items, _, _ = run([
        {"placeId": IDS["Quán 0"], "start": "07:30", "end": "08:15", "stay": [30, 45], "description": "Sáng."},
        {"placeId": IDS["Quán 1"], "start": "12:00", "end": "13:00", "description": "Trưa."},
        {"placeId": IDS["Quán 2"], "start": "18:30", "end": "19:30", "description": "Tối."},
    ])
    assert items[0]["_stay"] == (30, 45) and "_stay" not in items[1]


# ---------------------------------------------------------------- opening hours (2026-09-08 is a Tuesday)

def week(tuesday):
    return {"Tuesday": [tuesday]}


def run_with(rows, stops):
    ai = {"tripDescription": "", "days": [{"dayNumber": 1, "stops": stops}]}
    items, _, notes = materialize(ai, rows, [1], [date(2026, 9, 8)], "BALANCED", "vi", set(), fill_missing_meals=False)
    return {i["name"]: (i["startTime"][:5], i["endTime"][:5]) for i in items}, notes


def test_a_closed_stop_moves_to_the_nearest_open_gap():
    museum = row(50, "CULTURE_AND_HERITAGE", openHours=week("9 AM–5 PM"))
    placed, notes = run_with([museum], [{"placeId": museum["id"], "start": "08:00", "end": "09:30"}])
    assert placed == {"Điểm 50": ("09:00", "10:30")} and "moved to 09:00" in notes[0]


def test_two_sights_trade_slots_when_that_opens_both():
    night = row(51, "CULTURE_AND_HERITAGE", openHours=week("5 PM–11 PM"))
    day = row(52, "CULTURE_AND_HERITAGE", openHours=week("7 AM–8 PM"))
    placed, _ = run_with([night, day], [{"placeId": night["id"], "start": "09:00", "end": "10:30"},
                                        {"placeId": day["id"], "start": "18:00", "end": "19:30"}])
    assert placed == {"Điểm 52": ("09:00", "10:30"), "Điểm 51": ("18:00", "19:30")}


def test_a_place_closed_all_day_gives_way_to_an_open_one_or_goes():
    shut = row(53, "CULTURE_AND_HERITAGE", openHours=week("Closed"))
    unknown = row(54, "CULTURE_AND_HERITAGE")
    open_one = row(55, "CULTURE_AND_HERITAGE", openHours=week("8 AM–6 PM"))
    stops = [{"placeId": shut["id"], "start": "09:00", "end": "10:30"}]
    placed, _ = run_with([shut, unknown, open_one], stops)
    assert placed == {"Điểm 55": ("09:00", "10:30")}
    assert run_with([shut, unknown], stops)[0] == {}


def test_unknown_hours_and_a_short_overrun_change_nothing():
    unknown = row(56, "CULTURE_AND_HERITAGE")
    closing = row(57, "CULTURE_AND_HERITAGE", openHours=week("8 AM–5 PM"))
    placed, notes = run_with([unknown, closing], [{"placeId": unknown["id"], "start": "08:00", "end": "09:00"},
                                                  {"placeId": closing["id"], "start": "15:45", "end": "17:15"}])
    assert placed == {"Điểm 56": ("08:00", "09:00"), "Điểm 57": ("15:45", "17:15")} and notes == []


def test_an_added_meal_is_never_at_a_closed_venue():
    shut = row(60, "FOOD_AND_DRINK", openHours=week("5 PM–10 PM"), reviewRating=5.0, reviewCount=9000)
    lunch = row(61, "FOOD_AND_DRINK", openHours=week("10 AM–9 PM"))
    ai = {"days": [{"dayNumber": 1, "stops": []}]}
    items, _, _ = materialize(ai, [shut, lunch], [1], [date(2026, 9, 8)], "BALANCED", "vi", set())
    assert {i["name"]: i["_slot"] for i in items} == {"Quán 61": "LUNCH", "Quán 60": "DINNER"}
