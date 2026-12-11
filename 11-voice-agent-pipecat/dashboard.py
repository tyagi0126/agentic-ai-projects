"""Operations dashboard: today's floor load, upcoming bookings, and every call's transcript and tool calls.

Run:  streamlit run dashboard.py     (the bot writes to the same SQLite file)
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, time, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from host.reservations import CAPACITY_PER_SLOT, HOLD_SLOTS, RESTAURANT, SEATINGS, ReservationBook

load_dotenv()
st.set_page_config(page_title=f"{RESTAURANT} · Voice host", page_icon="🎙️", layout="wide")
book = ReservationBook(os.getenv("BOOKINGS_DB", "data/bookings.db"), tz=os.getenv("RESTAURANT_TZ", "Asia/Kolkata"))

st.title(f"🎙️ {RESTAURANT}: voice host operations")
st.caption("Pipecat · Groq Whisper STT → gpt-oss-120b with tools → Orpheus TTS · WebRTC · every booking passes deterministic rules")

bookings = pd.read_sql("SELECT * FROM bookings WHERE status = 'confirmed' ORDER BY day, time", book.conn)
log = pd.read_sql("SELECT * FROM call_log ORDER BY id", book.conn)
today = book.now().date()
upcoming = bookings[bookings.day >= today.isoformat()]

k = st.columns(4)
k[0].metric("Upcoming bookings", len(upcoming))
k[1].metric("Covers, next 7 days", int(upcoming[upcoming.day <= (today + timedelta(days=7)).isoformat()].party_size.sum()))
k[2].metric("Calls logged", log[log.kind == "call_started"].call_id.nunique())
k[3].metric("Tool calls", int((log.kind == "tool").sum()))

if bookings.empty and log.empty:
    st.info("No data yet. Make a call at http://localhost:7860, or run `python -m host.seed` for demo data.")
    st.stop()

tab_floor, tab_calls = st.tabs(["🍽️ Floor & bookings", "📞 Calls"])

with tab_floor:
    days = sorted(upcoming.day.unique()) or [today.isoformat()]
    day = st.selectbox("Date", days, format_func=lambda d: f"{date.fromisoformat(d):%a %d %b}")
    rows = upcoming[upcoming.day == day]

    def load(slot: time) -> int:  # covers seated during this half-hour (each booking holds 2 hours)
        s = datetime.combine(date.today(), slot)
        return int(sum(r.party_size for r in rows.itertuples()
                       if 0 <= (s - datetime.combine(date.today(), time.fromisoformat(r.time))).total_seconds() < HOLD_SLOTS * 1800))

    labels = [s.strftime("%H:%M") for s in SEATINGS]
    loads = [load(s) for s in SEATINGS]
    fig = go.Figure(go.Bar(x=labels, y=loads, marker_color=["#d62728" if v >= CAPACITY_PER_SLOT * 0.9 else "#6e40c9" for v in loads]))
    fig.add_hline(y=CAPACITY_PER_SLOT, line_dash="dash", annotation_text=f"capacity {CAPACITY_PER_SLOT}")
    fig.update_layout(title="Covers seated per half-hour (2-hour table hold)", height=330, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(rows[["time", "name", "party_size", "phone", "notes", "code"]], width="stretch", hide_index=True)

with tab_calls:
    calls = list(dict.fromkeys(log.call_id))[::-1]
    if not calls:
        st.caption("No calls yet.")
    else:
        cid = st.selectbox("Call", calls, format_func=lambda c: c + ("  (sample)" if c == "sample-call" else ""))
        events = log[log.call_id == cid]
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Transcript")
            ended = events[events.kind == "call_ended"]
            transcript = json.loads(ended.payload.iloc[-1])["transcript"] if not ended.empty else []
            if not transcript:
                st.caption("No transcript (the call is in progress or ended before anyone spoke).")
            for turn in transcript:
                st.chat_message("assistant" if turn["role"] == "assistant" else "user").write(turn["content"])
        with right:
            st.subheader("Tool calls")
            for e in events[events.kind == "tool"].itertuples():
                p = json.loads(e.payload)
                ok = "error" not in (p.get("result") or {})
                with st.expander(f"{'✅' if ok else '⚠️'} {p['name']}  ·  {e.at[11:19]}"):
                    st.json(p)
