from __future__ import annotations

import asyncio
import json
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from host.reservations import CAPACITY_PER_SLOT, BookingError, ReservationBook, normalize_phone
from host.tools import TOOLS, CallResources, book_table, cancel_booking, check_availability, restaurant_info

TZ = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 1, 10, 0, tzinfo=TZ)  # a Tuesday morning
FRI, MON = "2026-12-04", "2026-12-07"


@pytest.fixture()
def book() -> ReservationBook:
    return ReservationBook(":memory:", clock=lambda: NOW)


# ------------------------------------------------------------------ business rules
def test_happy_path_booking(book):
    assert book.check_availability(FRI, "19:30", 4)["available"]
    b = book.book("Asha Menon", "+91 98450 12345", FRI, "19:30", 4, "birthday")
    assert b.phone == "9845012345" and len(b.code) == 5 and not set(b.code) & set("O0I1")
    assert "Friday 04 December at 7:30 PM" in b.spoken()


@pytest.mark.parametrize("day,hhmm,party,msg", [
    (MON, "19:00", 2, "closed on Mondays"),
    (FRI, "16:00", 2, "lunch from 12"),
    (FRI, "19:15", 2, "half hour"),
    ("2026-11-28", "19:00", 2, "already passed"),
    ("2027-03-02", "19:00", 2, "60 days"),
    (FRI, "19:00", 12, "events team"),
    ("next friday", "19:00", 2, "year-month-day"),
])
def test_rules_return_speakable_errors(book, day, hhmm, party, msg):
    with pytest.raises(BookingError, match=msg):
        book.check_availability(day, hhmm, party)


def test_capacity_and_two_hour_hold_suggest_alternatives(book):
    for i in range(CAPACITY_PER_SLOT // 6):  # fill 19:00 with five parties of 6
        book.book(f"Guest {i}", f"98000000{i:02d}", FRI, "19:00", 6)
    res = book.check_availability(FRI, "20:00", 2)  # 20:00 overlaps the 19:00 two-hour hold
    assert not res["available"]
    assert "21:00" in res["alternatives"] and "20:00" not in res["alternatives"]
    assert book.check_availability(FRI, "21:00", 2)["available"]  # the hold has ended by 21:00
    assert book.check_availability(FRI, "13:00", 8)["available"]  # lunch is unaffected


def test_duplicate_booking_same_day_is_blocked(book):
    book.book("Ravi", "9845012345", FRI, "19:00", 2)
    with pytest.raises(BookingError, match="already a booking"):
        book.book("Ravi", "98450 12345", FRI, "13:00", 2)


def test_cancel_requires_code_and_matching_phone(book):
    b = book.book("Ravi", "9845012345", FRI, "19:00", 2)
    with pytest.raises(BookingError):
        book.cancel(b.code, "9999999999")
    assert book.cancel(" ".join(b.code.lower()), "98450-12345").status == "cancelled"  # spoken code "k 7 q x a" works
    assert book.find("9845012345") == []


def test_phone_normalisation():
    assert normalize_phone("+91 98450-12345") == "9845012345"
    with pytest.raises(BookingError):
        normalize_phone("12345")


# ------------------------------------------------------------------ pipecat tool layer
def _params(book, args):
    out = {}

    async def result_callback(result, **_):
        out["result"] = result

    return SimpleNamespace(app_resources=CallResources(book, "call-1"), arguments=args, result_callback=result_callback), out


def test_tools_return_data_or_speakable_error_and_log(book):
    p, out = _params(book, {})
    asyncio.run(check_availability(p, MON, "19:00", 2))
    assert "closed on Mondays" in out["result"]["error"]

    p, out = _params(book, {})
    asyncio.run(book_table(p, "Asha", "9845012345", FRI, "19:30", 3, "window seat"))
    code = out["result"]["code"]
    assert out["result"]["confirmed"] and book.get(code).notes == "window seat"

    p, out = _params(book, {})
    asyncio.run(cancel_booking(p, code, "9845012345"))
    assert out["result"]["cancelled"]

    p, out = _params(book, {})
    asyncio.run(restaurant_info(p, "vegan"))
    assert "jackfruit" in out["result"]["answer"]

    logged = [json.loads(r[0])["name"] for r in book.conn.execute("SELECT payload FROM call_log WHERE kind='tool'")]
    assert logged == ["check_availability", "book_table", "cancel_booking", "restaurant_info"]


def test_pipecat_builds_tool_schemas_from_docstrings():
    from pipecat.adapters.llm.schemas.direct_function import DirectFunctionWrapper

    schemas = {s.name: s for s in (DirectFunctionWrapper(f).to_function_schema() for f in TOOLS)}
    assert set(schemas) == {"check_availability", "book_table", "find_booking", "cancel_booking", "restaurant_info"}
    bt = schemas["book_table"]
    assert set(bt.required) == {"name", "phone", "date", "time", "party_size"}  # notes is optional
    assert bt.properties["party_size"]["type"] == "integer"
    assert "YYYY-MM-DD" in bt.properties["date"]["description"]


def test_services_build_offline(monkeypatch, book):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    import bot

    stt, llm, tts, context = bot.build_services(book)
    assert "Tuesday 01 December 2026" in bot.system_prompt(NOW)
    assert len(context.tools.standard_tools) == len(TOOLS)
