"""Reservation business logic for "Saffron Table", a fictional restaurant. Plain Python and SQLite, no voice code.

Keeping the rules here, not in prompts, means the LLM can't double-book, seat a party of 14, or book a Monday
(the restaurant is closed). The voice layer only translates speech into these calls.

Rules
* Open Tue–Sun. Lunch seatings 12:00–14:30, dinner 18:00–21:30, every 30 minutes.
* A booking holds its table for 2 hours (4 half-hour slots). Capacity is 30 covers per half-hour slot.
* Party size 1–8. Larger groups go to the events team.
* Bookings must be in the future and no more than 60 days ahead.
* Cancelling needs the confirmation code **and** the phone number on the booking (light identity check).
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
import string
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

RESTAURANT = "Saffron Table"
CAPACITY_PER_SLOT = 30
MAX_PARTY = 8
HOLD_SLOTS = 4  # 2 hours
MAX_DAYS_AHEAD = 60
CLOSED_WEEKDAYS = {0}  # Monday
SEATINGS = [time(h, m) for h, m in [(12, 0), (12, 30), (13, 0), (13, 30), (14, 0), (14, 30),
                                     (18, 0), (18, 30), (19, 0), (19, 30), (20, 0), (20, 30), (21, 0), (21, 30)]]

MENU = {
    "vegetarian": "About two-thirds of the menu is vegetarian, including the paneer tikka, dal makhani and the jackfruit biryani.",
    "vegan": "Vegan options include the jackfruit biryani, chana masala and coconut sorbet. Tell your server and they'll adapt other dishes.",
    "gluten": "Most curries and all rice dishes are gluten-free. Naan contains gluten; ask for rice or millet roti instead.",
    "nuts": "Several sauces use cashew paste. Please mention nut allergies when booking so the kitchen is warned.",
    "kids": "There is a children's menu and high chairs are available.",
    "parking": "Valet parking is available at dinner. There is a public car park two minutes' walk away.",
    "price": "Mains are 450 to 900 rupees. The tasting menu is 2,400 rupees per person.",
}


class BookingError(ValueError):
    """A rule violation, with a message the voice agent can read out."""


@dataclass
class Booking:
    code: str
    name: str
    phone: str
    day: str
    time: str
    party_size: int
    notes: str
    status: str

    def spoken(self) -> str:
        d = date.fromisoformat(self.day)
        return f"{self.name}, party of {self.party_size}, {d:%A %d %B} at {_say_time(self.time)}, confirmation {' '.join(self.code)}"


def _say_time(hhmm: str) -> str:
    t = time.fromisoformat(hhmm)
    return t.strftime("%I:%M %p").lstrip("0").replace(":00", "")


def normalize_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone)
    if not 10 <= len(digits) <= 15:
        raise BookingError("That phone number doesn't look complete. Could you repeat it, digit by digit?")
    return digits[-10:] if len(digits) > 10 and digits.startswith("91") else digits


class ReservationBook:
    def __init__(self, path: str | Path = ":memory:", tz: str = "Asia/Kolkata",
                 clock: Optional[Callable[[], datetime]] = None):
        self.tz = ZoneInfo(tz)
        self.clock = clock or (lambda: datetime.now(self.tz))
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS bookings (code TEXT PRIMARY KEY, name TEXT, phone TEXT, day TEXT, time TEXT,
                party_size INTEGER, notes TEXT, status TEXT, created_at TEXT);
            CREATE TABLE IF NOT EXISTS call_log (id INTEGER PRIMARY KEY, call_id TEXT, at TEXT, kind TEXT, payload TEXT);
        """)

    # ------------------------------------------------------------------ helpers
    def now(self) -> datetime:
        return self.clock()

    def _parse(self, day: str, hhmm: str) -> tuple[date, time]:
        try:
            d, t = date.fromisoformat(day), time.fromisoformat(hhmm)
        except ValueError as e:
            raise BookingError("I need the date as year-month-day and the time in 24-hour format.") from e
        if d.weekday() in CLOSED_WEEKDAYS:
            raise BookingError(f"We're closed on Mondays. {d:%A %d %B} isn't available, but Tuesday to Sunday are.")
        if t not in SEATINGS:
            raise BookingError("We seat lunch from 12 to 2:30 and dinner from 6 to 9:30, on the hour and half hour.")
        start = datetime.combine(d, t, self.tz)
        if start <= self.now():
            raise BookingError("That time has already passed.")
        if (d - self.now().date()).days > MAX_DAYS_AHEAD:
            raise BookingError(f"We only take bookings up to {MAX_DAYS_AHEAD} days ahead.")
        return d, t

    def covers_at(self, day: str, hhmm: str) -> int:
        """Peak covers in any half-hour slot that a new booking at hhmm would occupy."""
        t = time.fromisoformat(hhmm)
        rows = self.conn.execute("SELECT time, party_size FROM bookings WHERE day = ? AND status = 'confirmed'", (day,)).fetchall()
        peak = 0
        for i in range(HOLD_SLOTS):
            slot = (datetime.combine(date.today(), t) + timedelta(minutes=30 * i)).time()
            occupied = sum(p for bt, p in rows
                           if 0 <= (datetime.combine(date.today(), slot) - datetime.combine(date.today(), time.fromisoformat(bt))).total_seconds() < HOLD_SLOTS * 1800)
            peak = max(peak, occupied)
        return peak

    def _fits(self, day: str, hhmm: str, party: int) -> bool:
        return self.covers_at(day, hhmm) + party <= CAPACITY_PER_SLOT

    # ------------------------------------------------------------------ public API (what the tools call)
    def check_availability(self, day: str, hhmm: str, party_size: int) -> dict[str, Any]:
        if not 1 <= party_size <= MAX_PARTY:
            raise BookingError(f"We can book tables for up to {MAX_PARTY} people. For larger groups, our events team will call you back.")
        d, _ = self._parse(day, hhmm)
        if self._fits(day, hhmm, party_size):
            return {"available": True, "day": day, "time": hhmm, "party_size": party_size}
        target = time.fromisoformat(hhmm)
        alternatives = sorted(
            (s.strftime("%H:%M") for s in SEATINGS
             if datetime.combine(d, s, self.tz) > self.now() and self._fits(day, s.strftime("%H:%M"), party_size)),
            key=lambda s: abs(datetime.combine(d, time.fromisoformat(s)) - datetime.combine(d, target)))[:3]
        return {"available": False, "day": day, "time": hhmm, "party_size": party_size, "alternatives": sorted(alternatives)}

    def book(self, name: str, phone: str, day: str, hhmm: str, party_size: int, notes: str = "") -> Booking:
        name = name.strip()
        if len(name) < 2:
            raise BookingError("Could I have a name for the booking?")
        phone = normalize_phone(phone)
        avail = self.check_availability(day, hhmm, party_size)
        if not avail["available"]:
            alts = ", ".join(_say_time(a) for a in avail["alternatives"]) or "no other times that day"
            raise BookingError(f"Sorry, {_say_time(hhmm)} just filled up. Nearby options: {alts}.")
        dup = self.conn.execute("SELECT code FROM bookings WHERE phone = ? AND day = ? AND status = 'confirmed'", (phone, day)).fetchone()
        if dup:
            raise BookingError(f"There's already a booking for this number that day, confirmation {' '.join(dup[0])}. Should I change it instead?")
        code = self._new_code()
        self.conn.execute("INSERT INTO bookings VALUES (?,?,?,?,?,?,?,?,?)",
                          (code, name, phone, day, hhmm, party_size, notes.strip(), "confirmed", self.now().isoformat(timespec="seconds")))
        self.conn.commit()
        return self.get(code)

    def find(self, phone: str) -> list[Booking]:
        phone = normalize_phone(phone)
        rows = self.conn.execute("SELECT * FROM bookings WHERE phone = ? AND status = 'confirmed' AND day >= ? ORDER BY day, time",
                                 (phone, self.now().date().isoformat())).fetchall()
        return [Booking(*r[:8]) for r in rows]

    def cancel(self, code: str, phone: str) -> Booking:
        code = re.sub(r"[^A-Z0-9]", "", code.upper())
        booking = self.get(code)
        if not booking or booking.status != "confirmed" or booking.phone != normalize_phone(phone):
            raise BookingError("I couldn't find a confirmed booking with that code and phone number.")
        self.conn.execute("UPDATE bookings SET status = 'cancelled' WHERE code = ?", (code,))
        self.conn.commit()
        return self.get(code)

    def get(self, code: str) -> Optional[Booking]:
        row = self.conn.execute("SELECT * FROM bookings WHERE code = ?", (code,)).fetchone()
        return Booking(*row[:8]) if row else None

    def menu_info(self, topic: str) -> str:
        topic = topic.lower()
        for key, answer in MENU.items():
            if key in topic or topic in key:
                return answer
        return "I don't have that detail. I can note the question on the booking for the manager to call back."

    # ------------------------------------------------------------------ call log (for the dashboard)
    def log(self, call_id: str, kind: str, payload: Any) -> None:
        self.conn.execute("INSERT INTO call_log (call_id, at, kind, payload) VALUES (?,?,?,?)",
                          (call_id, self.now().isoformat(timespec="seconds"), kind, json.dumps(payload, default=str)))
        self.conn.commit()

    def _new_code(self) -> str:
        alphabet = "".join(c for c in string.ascii_uppercase + string.digits if c not in "O0I1")  # easy to say aloud
        while True:
            code = "".join(random.choices(alphabet, k=5))
            if not self.get(code):
                return code
