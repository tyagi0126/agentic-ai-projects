"""Voice host for Saffron Table: real-time speech-to-speech with tool calling, built on Pipecat.

    mic ─► WebRTC ─► Silero VAD + turn detection ─► Groq Whisper (STT) ─► gpt-oss-120b + tools ─► Orpheus TTS ─► speaker

Run:  python bot.py      then open http://localhost:7860 and click Connect (allow the microphone).
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair, LLMUserAggregatorParams
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.groq.tts import GroqTTSService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from host.reservations import MAX_PARTY, RESTAURANT, ReservationBook
from host.tools import TOOLS, CallResources

load_dotenv(override=True)


def system_prompt(now: datetime) -> str:
    return f"""You are the friendly phone host at {RESTAURANT}, an Indian restaurant. Today is {now:%A %d %B %Y}
and the time is {now:%H:%M}. Your words are spoken aloud: use short sentences, with no lists, emojis or markdown.

What you can do: check availability, book, look up and cancel reservations, and answer menu, dietary, kids,
parking and price questions with the restaurant_info tool.
- Opening hours: Tuesday to Sunday. Lunch seatings 12:00 to 14:30, dinner 18:00 to 21:30. Closed Mondays.
- Tables for 1 to {MAX_PARTY}. For bigger groups, offer an events-team callback.
- To book: get the date, time and party size, call check_availability, then collect a name and phone number.
  Read the details back and get a clear yes before calling book_table.
- Convert spoken dates to YYYY-MM-DD and times to 24-hour HH:MM yourself, using today's date above.
- Read confirmation codes letter by letter. Read phone numbers back in groups of digits.
- If a tool returns "error", say that message naturally and offer the alternatives. Never invent availability or codes.
- Ask one question at a time. If you didn't catch something, ask the guest to repeat it."""


def build_services(book: ReservationBook):
    """Build the STT, LLM, TTS and context. Kept separate from the transport so tests can build them offline."""
    key = os.environ["GROQ_API_KEY"]
    stt = GroqSTTService(api_key=key, settings=GroqSTTService.Settings(model=os.getenv("STT_MODEL", "whisper-large-v3-turbo")))
    llm = GroqLLMService(api_key=key, settings=GroqLLMService.Settings(
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"), system_instruction=system_prompt(book.now())))
    tts = GroqTTSService(api_key=key, settings=GroqTTSService.Settings(voice=os.getenv("TTS_VOICE", "autumn")))
    context = LLMContext(tools=TOOLS)
    return stt, llm, tts, context


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    book = ReservationBook(os.getenv("BOOKINGS_DB", "data/bookings.db"), tz=os.getenv("RESTAURANT_TZ", "Asia/Kolkata"))
    call_id = uuid.uuid4().hex[:8]
    stt, llm, tts, context = build_services(book)

    @llm.event_handler("on_function_calls_started")
    async def on_function_calls_started(service, function_calls):
        # Fill the silence while a tool runs. Dead air on a phone line feels like a dropped call.
        await tts.queue_frame(TTSSpeakFrame("One moment."))

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()))

    pipeline = Pipeline([
        transport.input(),
        stt,
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
        app_resources=CallResources(book=book, call_id=call_id),
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"Call {call_id} connected")
        book.log(call_id, "call_started", {})
        context.add_message({"role": "developer", "content": f"Greet the caller as the host of {RESTAURANT} and ask how you can help."})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await runner.cancel()

    try:
        await runner.run()
    finally:  # runs on hang-up, idle timeout, or a failed service: every call gets a transcript row
        transcript = [{"role": m.get("role"), "content": m.get("content")} for m in context.get_messages()
                      if isinstance(m, dict) and m.get("role") in ("user", "assistant") and m.get("content")]
        book.log(call_id, "call_ended", {"transcript": transcript})
        logger.info(f"Call {call_id} ended ({len(transcript)} turns)")


transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


async def bot(runner_args: RunnerArguments):
    """Entry point used by the Pipecat runner (and Pipecat Cloud)."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
