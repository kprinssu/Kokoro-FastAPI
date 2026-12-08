"""Synthesis lookahead: chunk N+1 synthesizes while chunk N encodes."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from api.src.inference.base import AudioChunk
from api.src.inference.kokoro_v1 import KokoroV1
from api.src.services import tts_service as ts
from api.src.services.streaming_audio_writer import StreamingAudioWriter

TEXT = " ".join(
    f"This is sentence number {word}." for word in ("one", "two", "three", "four")
)


@pytest.fixture(autouse=True)
def one_sentence_per_chunk(monkeypatch):
    monkeypatch.setattr(ts.settings, "target_min_tokens", 5)
    monkeypatch.setattr(ts.settings, "target_max_tokens", 30)


async def _service(events, fail_on=None):
    model_manager = MagicMock()
    model_manager.ensure_backend = AsyncMock()
    model_manager.get_backend = MagicMock(return_value=MagicMock(spec=KokoroV1))

    inference_lock = asyncio.Lock()  # stands in for KokoroV1._inference_lock

    async def generate(text, voice, **kwargs):
        try:
            async with inference_lock:
                events.append(("model_start", text))
                await asyncio.sleep(0.03)
        except asyncio.CancelledError:
            events.append(("model_cancelled", text))
            raise
        if fail_on and fail_on in text:
            raise RuntimeError("Generation failed: boom")
        events.append(("model_end", text))
        level = (len(text) % 7 + 1) / 10
        yield AudioChunk(audio=np.full(4800, level, dtype=np.float32))

    model_manager.generate = generate

    with (
        patch("api.src.services.tts_service.get_model_manager", new=AsyncMock()) as mm,
        patch("api.src.services.tts_service.get_voice_manager", new=AsyncMock()),
    ):
        mm.return_value = model_manager
        service = await ts.TTSService.create()
    service.get_voices_path = AsyncMock(
        side_effect=lambda voice: (voice, f"/path/to/{voice}.pt")
    )
    return service


@pytest.fixture
def slow_encoder(monkeypatch):
    events = []
    real = StreamingAudioWriter.write_chunk

    def write_chunk(self, audio_data=None, finalize=False):
        if not finalize:
            events.append(("encode_start", None))
            time.sleep(0.03)
            events.append(("encode_end", None))
        return real(self, audio_data, finalize=finalize)

    monkeypatch.setattr(StreamingAudioWriter, "write_chunk", write_chunk)
    return events


async def _stream_bytes(service, fmt="wav"):
    writer = StreamingAudioWriter(fmt, sample_rate=24000)
    try:
        return b"".join(
            [
                chunk.output
                async for chunk in service.generate_audio_stream(
                    TEXT, "af_heart", writer, output_format=fmt
                )
                if chunk.output
            ]
        )
    finally:
        writer.close()


async def test_next_chunk_synthesizes_while_current_encodes(slow_encoder):
    events = slow_encoder
    service = await _service(events)

    await _stream_bytes(service)

    kinds = [kind for kind, _ in events]
    assert kinds.count("model_start") == 4
    first_encode_end = kinds.index("encode_end")
    second_model_start = [i for i, k in enumerate(kinds) if k == "model_start"][1]
    assert second_model_start < first_encode_end


async def test_lookahead_output_matches_sequential():
    service = await _service([])
    prefetched = await _stream_bytes(service, "mp3")

    async def no_lookahead(items, speed, return_timestamps):
        async for item in items:
            yield (*item, None)

    service._lookahead = no_lookahead
    sequential = await _stream_bytes(service, "mp3")

    assert prefetched and prefetched == sequential


async def test_closed_stream_cancels_prefetch():
    events = []
    service = await _service(events)
    writer = StreamingAudioWriter("wav", sample_rate=24000)
    stream = service.generate_audio_stream(TEXT, "af_heart", writer)

    await anext(stream)
    await stream.aclose()
    writer.close()

    assert ("model_cancelled", "This is sentence number two.") in events
    others = asyncio.all_tasks() - {asyncio.current_task()}
    assert not [t for t in others if "_synthesize" in repr(t.get_coro())]


async def test_prefetched_failure_reaches_the_caller():
    service = await _service([], fail_on="three")
    with pytest.raises(RuntimeError, match="boom"):
        await _stream_bytes(service)
