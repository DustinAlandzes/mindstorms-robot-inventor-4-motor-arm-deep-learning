"""Speech input: AWS Transcribe streaming from the microphone, or typed text."""
from __future__ import annotations

import asyncio
from typing import Any, Protocol

SAMPLE_RATE = 16_000


class Listener(Protocol):
    async def listen(self) -> str | None:
        """Return the next utterance, or None when the user wants to quit."""
        ...


class TypedListener:
    """Keyboard fallback; also what tests use."""

    async def listen(self) -> str | None:
        try:
            text = await asyncio.to_thread(input, "goal> ")
        except EOFError:
            return None
        text = text.strip()
        return None if text in ("q", "quit", "exit") else text


def final_transcript(results: list[tuple[bool, str]]) -> str:
    """Join the non-partial transcripts of one Transcribe stream."""
    return " ".join(text.strip() for partial, text in results if not partial and text.strip())


class TranscribeListener:
    """Push to talk: press Enter, speak, press Enter. Needs ``amazon-transcribe`` and ``sounddevice``.

    Credentials come from the normal AWS chain (env vars or ``~/.aws``).
    """

    def __init__(self, region: str = "us-east-1", language: str = "en-US", device: int | str | None = None) -> None:
        self.region = region
        self.language = language
        self.device = device

    async def listen(self) -> str | None:
        from amazon_transcribe.client import TranscribeStreamingClient
        from amazon_transcribe.handlers import TranscriptResultStreamHandler
        from amazon_transcribe.model import TranscriptEvent
        import sounddevice

        loop = asyncio.get_running_loop()
        typed = await asyncio.to_thread(input, "Press Enter to talk (q to quit): ")
        if typed.strip() in ("q", "quit", "exit"):
            return None
        client = TranscribeStreamingClient(region=self.region)
        stream = await client.start_stream_transcription(
            language_code=self.language, media_sample_rate_hz=SAMPLE_RATE, media_encoding="pcm"
        )
        results: list[tuple[bool, str]] = []

        class Handler(TranscriptResultStreamHandler):  # type: ignore[misc]
            async def handle_transcript_event(self, transcript_event: TranscriptEvent) -> None:
                for result in transcript_event.transcript.results:
                    if result.alternatives:
                        results.append((bool(result.is_partial), result.alternatives[0].transcript))

        def on_audio(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            asyncio.run_coroutine_threadsafe(stream.input_stream.send_audio_event(audio_chunk=bytes(indata)), loop)

        print("Listening... press Enter to stop.")
        with sounddevice.RawInputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=3200, device=self.device, callback=on_audio
        ):
            handler_task = asyncio.create_task(Handler(stream.output_stream).handle_events())
            await asyncio.to_thread(input)
        await stream.input_stream.end_stream()
        await handler_task
        text = final_transcript(results)
        print(f"heard: {text!r}")
        return text or ""
