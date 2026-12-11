# 11 · Real-time Voice Agent with Pipecat: a restaurant phone host that takes bookings

Talk to **"Saffron Table"** in your browser. The agent listens over **WebRTC** and detects turns with
**Silero VAD**. It transcribes with **Whisper**, reasons and calls tools with **gpt-oss-120b**, and replies in a
natural voice through **Orpheus TTS**, all on Groq with a single API key. It checks availability, books,
finds and cancels reservations, and answers menu questions. **Every booking passes deterministic business rules
in code**, so the model can't double-book or seat a party on the day the restaurant is closed.

![stack](https://img.shields.io/badge/framework-Pipecat%201.17-7c3aed) ![stack](https://img.shields.io/badge/STT-Whisper%20large--v3--turbo-f55036) ![stack](https://img.shields.io/badge/LLM-gpt--oss--120b-f55036) ![stack](https://img.shields.io/badge/TTS-Orpheus-f55036) ![stack](https://img.shields.io/badge/transport-WebRTC-2ea44f) ![stack](https://img.shields.io/badge/UI-Pipecat%20client%20%2B%20Streamlit-ff4b4b)

## Architecture

```mermaid
flowchart LR
    MIC[🎤 Browser mic] -- WebRTC --> IN[SmallWebRTC input]
    IN --> STT[Groq Whisper STT]
    STT --> UA[User aggregator<br/>Silero VAD · turn detection]
    UA --> LLM[gpt-oss-120b<br/>+ 5 tools]
    LLM -- function call --> T[Direct functions<br/>check · book · find · cancel · info]
    T --> R[(ReservationBook<br/>SQLite · business rules)]
    LLM --> TTS[Orpheus TTS]
    TTS --> OUT[SmallWebRTC output] -- WebRTC --> SPK[🔊 Browser]
    OUT --> AA[Assistant aggregator → context]
    R --> D[Streamlit ops dashboard<br/>floor load · bookings · transcripts]
```

## Voice-specific design choices

| Choice | Why |
|---|---|
| **Business rules in Python, not in the prompt** | Hours, the Monday closure, 30-cover capacity with a **2-hour table hold**, party size ≤ 8, the 60-day horizon and no same-day duplicate bookings all live in `host/reservations.py`. The prompt explains them, but code enforces them. |
| **Errors are sentences, not exceptions** | "We're closed on Mondays…" comes back as `{"error": ...}`, and the LLM says it naturally. A failed tool must never mean dead air. |
| **Alternatives on a full slot** | When 20:00 is full, `check_availability` returns the nearest free seatings, the way a human host would. |
| **"One moment." filler on tool calls** | The `on_function_calls_started` handler speaks while the tool runs. Silence on a call sounds like a dropped line. |
| **Speech-friendly identifiers** | Confirmation codes avoid `O/0/I/1`, are read letter by letter, and parse from spoken input ("k 7 q x a"). Phone numbers are normalised (`+91 98450-12345` → `9845012345`). |
| **Confirm before writing** | The prompt requires reading details back and getting a yes before `book_table`. Cancelling needs the code **and** the phone number. |
| **Tool schemas from docstrings** | Pipecat direct functions: the signature and the `Args:` section become the JSON schema. A test asserts required versus optional fields. |
| **Per-call state through `app_resources`** | The reservation book and call ID reach the tools through `PipelineWorker(app_resources=...)`, with no globals. |
| **Transcript on every exit path** | It's logged in `finally`, so hang-ups, idle timeouts and provider failures all leave an auditable record. |
| **`ProcessorUnusablePolicy.END`** | If a provider fails (a bad key or an outage), the call ends cleanly instead of hanging. |

## How it works

**In short:** A phone-style voice agent for a restaurant, running in real time in the browser. Pipecat streams
audio frames through a pipeline: **voice activity detection → speech-to-text → LLM with tools → text-to-speech**.
The LLM can check availability and book, but **every booking passes rules enforced in Python**, so the agent can't
double-book or seat a party on the day the restaurant is closed.

### One conversation turn, step by step
1. The browser streams mic audio over **WebRTC** (`SmallWebRTCTransport`, via Pipecat's runner and prebuilt client).
2. **Silero VAD** inside the user aggregator detects when you stop speaking, which ends the turn. Speaking over the bot interrupts it.
3. **Groq Whisper** (`whisper-large-v3-turbo`) transcribes the turn, and the **user aggregator** appends it to the `LLMContext`.
4. **gpt-oss-120b** replies, or calls a tool. `on_function_calls_started` immediately speaks "One moment." so there's no dead air.
5. A **direct function** (e.g. `check_availability`) runs. It gets the `ReservationBook` via `params.app_resources`,
   applies the rules, logs the call, and returns data or `{"error": "a sentence the bot can say"}`.
6. The LLM verbalises the result. **Orpheus TTS** streams audio back over WebRTC, and the **assistant aggregator** records what was said.
7. When the call ends (hang-up, idle timeout or provider failure), the `finally` block logs the transcript for the dashboard.

### Module map
| File | Responsibility |
|---|---|
| `bot.py` | Pipeline assembly, `system_prompt()` (includes today's date), `build_services()`, event handlers, the runner entry point |
| `host/reservations.py` | `ReservationBook`: hours, capacity with a 2-hour hold, alternatives, duplicate and cancel checks, call log (SQLite) |
| `host/tools.py` | 5 Pipecat direct functions; the docstrings *are* the tool schemas; the `{"error": ...}` contract |
| `host/seed.py` | Demo bookings and a labelled sample call |
| `dashboard.py` | Streamlit: floor load per half-hour, bookings, call transcripts and tool calls |
| `tests/` | 15 tests: every rule, capacity maths, tool contracts, **generated tool schemas**, building the services offline |

### Design Q&A
- **What makes voice harder than chat?** Latency (people notice anything over ~1 s), turn-taking (when has the user
  finished?), interruptions, and the fact that output is *spoken*: no markdown, and IDs must be spelled out.
- **How do you handle latency?** Streaming at every stage, fast inference (Groq), short responses, and filler speech during tool calls.
- **Why put rules in code?** LLMs are probabilistic. Capacity and opening hours are not. The prompt explains the rules, but the code enforces them.
- **How would you take it to a real phone line?** Swap the transport (Twilio or Daily) in `transport_params`. The pipeline stays the
  same, and Pipecat Cloud can run the same `bot()` entry point.

## Run it

```bash
cd 11-voice-agent-pipecat
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add GROQ_API_KEY

python bot.py                     # → open http://localhost:7860, click Connect, allow the microphone
streamlit run dashboard.py        # second terminal: bookings, floor load and call transcripts
python -m host.seed               # optional: demo bookings and one labelled sample call
```

Try saying: *"Table for four this Friday at seven thirty"*, *"Is there anything vegan?"*, *"Can I book Monday?"*
or *"Cancel my booking"*.

The same `bot()` entry point runs on **Pipecat Cloud**. Swapping the transport (Daily, Twilio or LiveKit) is a
change to the `transport_params` dict. The pipeline itself stays the same.

## Tests

```bash
pytest -q      # 15 tests, no API key or microphone needed
```
The tests cover:
- the booking rules: closed days, hours, half-hour seatings, past and too-far dates, party limits, unparseable dates
- **capacity with a 2-hour hold**, plus suggested alternatives
- duplicate protection
- cancel verification, including a code typed with spaces as if spoken
- phone normalisation
- each tool handler's data/error contract and call logging
- **Pipecat's generated tool schemas**
- building the Groq STT/LLM/TTS services offline

The full WebRTC path was also checked in headless Chromium with a fake microphone: SDP/ICE negotiation,
`on_client_connected`, and the LLM request.
