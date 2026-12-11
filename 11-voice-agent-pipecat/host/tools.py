"""Pipecat direct functions: the voice agent's tools.

Pipecat builds each tool's JSON schema from the signature and the docstring's ``Args:`` section. The first
parameter is always ``params: FunctionCallParams``. Shared state (the reservation book and the call ID) reaches
the handlers through ``PipelineWorker(app_resources=...)`` instead of globals.

Every handler returns a dict with either the data or ``{"error": "..."}``. Rule violations are *expected* in a
phone conversation ("we're closed Mondays"). They return a sentence the LLM can say, never an exception.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from host.reservations import BookingError, ReservationBook


@dataclass
class CallResources:
    book: ReservationBook
    call_id: str


async def _respond(params: Any, name: str, fn) -> None:
    res: CallResources = params.app_resources
    try:
        result = fn(res.book)
    except BookingError as e:
        result = {"error": str(e)}
    res.book.log(res.call_id, "tool", {"name": name, "args": dict(params.arguments or {}), "result": result})
    await params.result_callback(result)


async def check_availability(params, date: str, time: str, party_size: int):
    """Check whether a table is free. Call this before booking.

    Args:
        date: Reservation date in ISO format YYYY-MM-DD. Resolve words like "Friday" using today's date from the instructions.
        time: Seating time in 24-hour HH:MM, on the hour or half hour, e.g. "19:30".
        party_size: Number of guests, 1 to 8.
    """
    await _respond(params, "check_availability", lambda b: b.check_availability(date, time, int(party_size)))


async def book_table(params, name: str, phone: str, date: str, time: str, party_size: int, notes: str = ""):
    """Create a reservation. Only call after the guest has confirmed the details you read back to them.

    Args:
        name: Guest's name for the booking.
        phone: Guest's phone number, digits only.
        date: Reservation date, YYYY-MM-DD.
        time: Seating time, 24-hour HH:MM.
        party_size: Number of guests, 1 to 8.
        notes: Optional notes such as allergies, a birthday, or a high chair.
    """
    def _book(b: ReservationBook) -> dict[str, Any]:
        booking = b.book(name, phone, date, time, int(party_size), notes)
        return {"confirmed": True, "code": booking.code, "summary": booking.spoken()}

    await _respond(params, "book_table", _book)


async def find_booking(params, phone: str):
    """Look up a guest's upcoming reservations by phone number.

    Args:
        phone: The phone number the booking was made with.
    """
    await _respond(params, "find_booking", lambda b: {"bookings": [{"summary": x.spoken(), "code": x.code} for x in b.find(phone)]})


async def cancel_booking(params, confirmation_code: str, phone: str):
    """Cancel a reservation. Requires both the confirmation code and the phone number on the booking.

    Args:
        confirmation_code: The 5-character code from the booking, e.g. "K7QXA".
        phone: The phone number the booking was made with.
    """
    await _respond(params, "cancel_booking", lambda b: {"cancelled": True, "summary": b.cancel(confirmation_code, phone).spoken()})


async def restaurant_info(params, topic: str):
    """Answer questions about the menu, dietary options, children, parking or prices.

    Args:
        topic: One or two keywords, e.g. "vegan", "gluten", "nuts", "kids", "parking", "price".
    """
    await _respond(params, "restaurant_info", lambda b: {"answer": b.menu_info(topic)})


TOOLS = [check_availability, book_table, find_booking, cancel_booking, restaurant_info]
