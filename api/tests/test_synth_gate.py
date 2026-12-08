"""Synthesis admission gate: serialization, timeout, slot handback, and the 503 it answers."""

import asyncio
import gc
import json
from contextlib import suppress
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.src.inference.base import AudioChunk
from api.src.main import app
from api.src.services.tts_service import SynthesisSaturatedError, TTSService, _SynthGate

client = TestClient(app)


async def test_gate_caps_concurrent_holders():
    gate = _SynthGate(2, 5)
    active = 0
    max_active = 0

    async def worker():
        nonlocal active, max_active
        slot = await gate.acquire()
        try:
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            active -= 1
        finally:
            gate.release(slot)

    await asyncio.gather(*(worker() for _ in range(6)))
    assert max_active == 2


async def test_gate_waits_in_arrival_order():
    gate = _SynthGate(1, 5)
    order = []
    holder = await gate.acquire()

    async def worker(name):
        slot = await gate.acquire()
        order.append(name)
        gate.release(slot)

    tasks = [asyncio.create_task(worker(name)) for name in ("b", "c")]
    await asyncio.sleep(0)
    gate.release(holder)
    await asyncio.gather(*tasks)
    assert order == ["b", "c"]


async def test_gate_timeout_raises_and_slot_stays_usable():
    gate = _SynthGate(1, 0.05)
    slot = await gate.acquire()
    with pytest.raises(SynthesisSaturatedError):
        await gate.acquire()
    gate.release(slot)
    slot = await asyncio.wait_for(gate.acquire(), 1)
    gate.release(slot)


async def test_gate_release_is_idempotent():
    gate = _SynthGate(1, 5)
    slot = await gate.acquire()
    gate.release(slot)
    gate.release(slot)
    assert gate._active == 0
    slot = await asyncio.wait_for(gate.acquire(), 1)
    gate.release(slot)


async def test_cancelled_waiter_returns_slot():
    gate = _SynthGate(1, 5)
    slot = await gate.acquire()
    waiter = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    gate.release(slot)
    slot = await asyncio.wait_for(gate.acquire(), 1)
    gate.release(slot)


async def test_disabled_gate_admits_all():
    gate = _SynthGate(0, 0.01)
    slot = await gate.acquire()
    await gate.acquire()
    assert gate._active == 0
    gate.release(slot)


async def _stubbed_service(chunk_delay: float):
    """A TTSService whose chunk processing sleeps, so overlap is observable."""
    with (
        patch(
            "api.src.services.tts_service.get_model_manager", new=AsyncMock()
        ) as mock_get_model,
        patch("api.src.services.tts_service.get_voice_manager", new=AsyncMock()),
    ):
        mock_get_model.return_value = AsyncMock()
        service = await TTSService.create()

    service.get_voices_path = AsyncMock(
        side_effect=lambda voice: (voice, f"/path/to/{voice}.pt")
    )

    state = {"active": 0, "max_active": 0}

    async def fake_process_chunk(text, *args, **kwargs):
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        if chunk_delay:
            await asyncio.sleep(chunk_delay)
        state["active"] -= 1
        yield AudioChunk(audio=np.zeros(2400, dtype=np.int16), word_timestamps=[])

    service._process_chunk = fake_process_chunk
    service.chunk_state = state
    return service


async def _stream_one(service, index: int):
    async for _ in service.generate_audio_stream(
        f"Chunk number {index} for the test.", "af_heart", MagicMock()
    ):
        pass


async def test_service_serializes_streams_under_cap():
    service = await _stubbed_service(chunk_delay=0.02)
    service.synth_gate = _SynthGate(1, 5)

    await asyncio.gather(_stream_one(service, 0), _stream_one(service, 1))

    assert service.chunk_state["max_active"] == 1


async def test_service_releases_gate_on_error():
    service = await _stubbed_service(chunk_delay=0.0)
    service.synth_gate = _SynthGate(1, 5)

    async def boom(*args, **kwargs):
        yield AudioChunk(audio=np.zeros(2400, dtype=np.int16), word_timestamps=[])
        raise RuntimeError("chunk blew up")

    service._process_chunk = boom
    with pytest.raises(RuntimeError):
        async for _ in service.generate_audio_stream(
            "Hello there.", "af_heart", MagicMock()
        ):
            pass
    assert service.synth_gate._active == 0


async def test_service_saturated_stream_raises_saturated():
    service = await _stubbed_service(chunk_delay=0.3)
    service.synth_gate = _SynthGate(1, 0.05)

    first = asyncio.create_task(_stream_one(service, 0))
    await asyncio.sleep(0.1)  # first stream holds the gate by now
    with pytest.raises(SynthesisSaturatedError):
        await _stream_one(service, 1)
    await first
    assert service.synth_gate._active == 0


async def test_service_handed_slot_is_not_reacquired():
    """A stream holds the slot the router waited for instead of queueing a second one."""
    service = await _stubbed_service(chunk_delay=0.02)
    service.synth_gate = _SynthGate(1, 0.05)
    slot = await service.synth_gate.acquire()

    async for _ in service.generate_audio_stream(
        "Chunk number 0 for the test.", "af_heart", MagicMock(), slot=slot
    ):
        pass

    assert service.synth_gate._active == 0


async def test_phoneme_path_raises_when_saturated():
    """generate_from_phonemes queues like every other synthesis path."""
    service = await _stubbed_service(chunk_delay=0.0)
    service.synth_gate = _SynthGate(1, 0.05)
    slot = await service.synth_gate.acquire()
    with pytest.raises(SynthesisSaturatedError):
        await service.generate_from_phonemes("halˈoʊ", "af_heart")
    service.synth_gate.release(slot)


def test_dev_phonemes_answers_503_when_gate_full():
    service = AsyncMock(spec=TTSService)
    service.list_voices.return_value = ["af_heart"]
    service.acquire_synth_slot.side_effect = SynthesisSaturatedError(
        "Synthesis queue full: 1 request(s) in flight"
    )
    with patch.object(TTSService, "create", AsyncMock(return_value=service)):
        response = client.post(
            "/dev/generate_from_phonemes",
            json={"phonemes": "həlˈO", "voice": "af_heart"},
        )
    assert response.status_code == 503
    assert response.json()["detail"]["error"] == "server_busy"


def test_captioned_speech_answers_503_when_gate_full():
    service = AsyncMock(spec=TTSService)
    service.list_voices.return_value = ["test_voice"]
    service.acquire_synth_slot.side_effect = SynthesisSaturatedError(
        "Synthesis queue full: 1 request(s) in flight"
    )
    with patch.object(TTSService, "create", AsyncMock(return_value=service)):
        response = client.post(
            "/dev/captioned_speech",
            json={
                "model": "kokoro",
                "voice": "test_voice",
                "input": "Hello there.",
                "stream": True,
            },
        )
    assert response.status_code == 503
    assert response.json()["detail"]["error"] == "server_busy"


def test_speech_answers_503_when_gate_full():
    service = MagicMock()
    service.list_voices = AsyncMock(return_value=["af_heart"])
    service.acquire_synth_slot = AsyncMock(
        side_effect=SynthesisSaturatedError(
            "Synthesis queue full: 1 request(s) in flight"
        )
    )

    with patch(
        "api.src.routers.openai_compatible.get_tts_service",
        new=AsyncMock(return_value=service),
    ):
        response = client.post(
            "/v1/audio/speech",
            json={
                "model": "kokoro",
                "input": "Hello there.",
                "voice": "af_heart",
                "stream": True,
            },
        )

    assert response.status_code == 503
    assert response.json()["detail"]["error"] == "server_busy"


async def test_second_speech_request_waits_for_the_slot():
    """With cap 1 a second request waits before its response starts, then succeeds."""
    service = await _stubbed_service(chunk_delay=0.25)
    service.synth_gate = _SynthGate(1, 5)
    service.list_voices = AsyncMock(return_value=["af_heart"])

    with patch(
        "api.src.routers.openai_compatible.get_tts_service",
        new=AsyncMock(return_value=service),
    ):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            payload = {
                "model": "kokoro",
                "input": "Hello there.",
                "voice": "af_heart",
                "stream": True,
            }
            first = asyncio.create_task(ac.post("/v1/audio/speech", json=payload))
            await asyncio.sleep(0.1)  # the first request holds the slot by now
            second = asyncio.create_task(ac.post("/v1/audio/speech", json=payload))
            responses = await asyncio.gather(first, second)

    assert [response.status_code for response in responses] == [200, 200]
    assert service.chunk_state["max_active"] == 1


async def test_stream_dropped_before_body_returns_its_slot():
    """A response that never starts its body (client gone) still frees the slot."""
    service = await _stubbed_service(chunk_delay=0.0)
    service.synth_gate = _SynthGate(1, 0.2)
    service.list_voices = AsyncMock(return_value=["af_heart"])
    body = json.dumps(
        {
            "model": "kokoro",
            "input": "Hello there.",
            "voice": "af_heart",
            "stream": True,
        }
    ).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/audio/speech",
        "raw_path": b"/v1/audio/speech",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
        "client": ("test", 1),
        "server": ("test", 80),
    }
    messages = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            raise OSError("client gone")

    with patch(
        "api.src.routers.openai_compatible.get_tts_service",
        new=AsyncMock(return_value=service),
    ):
        with suppress(Exception):
            await app(scope, receive, send)

    gc.collect()
    await asyncio.sleep(0)
    await asyncio.wait_for(service.acquire_synth_slot(), 1)
