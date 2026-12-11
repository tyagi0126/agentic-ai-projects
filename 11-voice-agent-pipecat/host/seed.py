"""Seed demo bookings and one clearly labelled sample call, so the dashboard has something to show before a real call.

Run:  python -m host.seed
"""

from __future__ import annotations

import os
import random
from datetime import timedelta

from host.reservations import SEATINGS, BookingError, ReservationBook

SAMPLE_TRANSCRIPT = [
    {"role": "assistant", "content": "Good evening, Saffron Table. How can I help?"},
    {"role": "user", "content": "Hi, can I get a table for four this Friday around seven thirty?"},
    {"role": "assistant", "content": "One moment. Yes, 7:30 on Friday is free for four. May I have a name and phone number?"},
    {"role": "user", "content": "Asha Menon, nine eight four five zero, one two three four five."},
    {"role": "assistant", "content": "Asha Menon, party of four, Friday at 7:30, phone 98450 12345. Shall I confirm?"},
    {"role": "user", "content": "Yes please, and it's a birthday."},
    {"role": "assistant", "content": "Done. Your confirmation code is K, 7, Q, X, A. We'll have a little something for the birthday."},
]


def seed(book: ReservationBook, n: int = 40, seed: int = 7) -> int:
    rng = random.Random(seed)
    names = ["Asha", "Ravi", "Meera", "Karan", "Ishita", "Dev", "Nisha", "Arjun", "Leela", "Vikram", "Sara", "Tom"]
    made = 0
    for i in range(n * 3):
        if made >= n:
            break
        day = (book.now().date() + timedelta(days=rng.randint(1, 10))).isoformat()
        hhmm = rng.choice(SEATINGS[6:] * 3 + SEATINGS[:6]).strftime("%H:%M")  # dinner-heavy
        try:
            book.book(f"{rng.choice(names)} (demo)", f"9{rng.randint(100000000, 999999999)}", day, hhmm,
                      rng.choice([2, 2, 2, 3, 4, 4, 5, 6, 8]))
            made += 1
        except BookingError:
            continue
    book.log("sample-call", "call_started", {"sample": True})
    book.log("sample-call", "tool", {"name": "check_availability", "args": {"date": "(Friday)", "time": "19:30", "party_size": 4},
                                     "result": {"available": True}})
    book.log("sample-call", "tool", {"name": "book_table", "args": {"name": "Asha Menon", "party_size": 4},
                                     "result": {"confirmed": True, "code": "K7QXA"}})
    book.log("sample-call", "call_ended", {"transcript": SAMPLE_TRANSCRIPT, "sample": True})
    return made


if __name__ == "__main__":
    b = ReservationBook(os.getenv("BOOKINGS_DB", "data/bookings.db"), tz=os.getenv("RESTAURANT_TZ", "Asia/Kolkata"))
    print(f"Seeded {seed(b)} demo bookings and one sample call into {os.getenv('BOOKINGS_DB', 'data/bookings.db')}")
