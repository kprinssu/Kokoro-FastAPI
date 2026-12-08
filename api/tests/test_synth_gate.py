"""Synthesis admission gate: serialization, timeout, slot handback, and the 503 it answers."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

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
        await gate.acquire()
        try:
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            active -= 1
        finally:
            gate.release()

    await asyncio.gather(*(worker() for _ in range(6)))
    assert max_active == 2


async def test_gate_waits_in_arrival_order():
    gate = _SynthGate(1, 5)
    order = []
    await gate.acquire()

    async def worker(name):
        await gate.acquire()
        order.append(name)
        gate.release()

    tasks = [asyncio.create_task(worker(name)) for name in ("b", "c")]
    await asyncio.sleep(0)
    gate.release()
    await asyncio.gather(*tasks)
    assert order == ["b", "c"]


async def test_gate_timeout_raises_and_slot_stays_usable():
    gate = _SynthGate(1, 0.05)
    await gate.acquire()
    with pytest.raises(SynthesisSaturatedError):
        await gate.acquire()
    gate.release()
    await asyncio.wait_for(gate.acquire(), 1)
    gate.release()


async def test_cancelled_waiter_returns_slot():
    gate = _SynthGate(1, 5)
    await gate.acquire()
    waiter = asyncio.create_task(gate.acquire())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    gate.release()
    await asyncio.wait_for(gate.acquire(), 1)
    gate.release()


async def test_disabled_gate_admits_all():
    gate = _SynthGate(0, 0.01)
    await gate.acquire()
    await gate.acquire()
    assert gate._active == 0
    gate.check_capacity()


def test_check_capacity_raises_when_full():
    gate = _SynthGate(1, 5)
    gate._active = 1
    with pytest.raises(SynthesisSaturatedError):
        gate.check_capacity()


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


def test_speech_answers_503_when_gate_full():
    service = MagicMock()
    service.list_voices = AsyncMock(return_value=["af_heart"])
    service.check_synth_capacity.side_effect = SynthesisSaturatedError(
        "Synthesis queue full: 1 request(s) in flight"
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
