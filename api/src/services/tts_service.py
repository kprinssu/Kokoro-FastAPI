"""TTS service using model and voice managers."""

import asyncio
import hashlib
import os
import re
import tempfile
import time
import weakref
from collections import deque
from contextlib import nullcontext, suppress
from typing import AsyncGenerator, Dict, List, Optional, Tuple

import numpy as np
import torch
from loguru import logger

from ..core.config import settings
from ..inference.base import AudioChunk
from ..inference.kokoro_v1 import VOICE_CACHE_SIZE, KokoroV1
from ..inference.model_manager import (
    ModelManager,
    get_manager as get_model_manager,
)
from ..inference.voice_manager import get_manager as get_voice_manager
from ..structures.schemas import NormalizationOptions, clamp_rate
from .audio import AudioNormalizer, AudioService
from .streaming_audio_writer import StreamingAudioWriter, set_wav_sizes
from .text_processing.text_processor import (
    check_pause_budget,
    smart_split,
    split_by_voice,
)


def _prune_oldest(directory: str, keep: int) -> None:
    entries = sorted(os.scandir(directory), key=lambda e: e.stat().st_mtime)
    for entry in entries[:-keep]:
        try:
            os.remove(entry.path)
        except OSError:
            pass


async def _replay(chunks: List[AudioChunk]) -> AsyncGenerator[AudioChunk, None]:
    for chunk in chunks:
        yield chunk


class SynthesisSaturatedError(RuntimeError):
    """The synthesis concurrency cap is full and the queue wait timed out."""


class _SynthGate:
    """Admission control for in-flight synthesis requests.

    Caps how many requests synthesize at once; the rest wait in arrival
    order and SynthesisSaturatedError is raised once the timeout expires.
    A cap of 0 or less disables the gate.

    acquire returns a slot token and release is idempotent per token, so a
    slot a router pre-acquired for a stream and the generator holding it can
    each release it without double counting.
    """

    def __init__(self, cap: int, timeout_s: float):
        self._cap = cap
        self._timeout_s = timeout_s
        self._active = 0
        self._waiters: deque = deque()
        self._held: set = set()
        self._next_slot = 0

    @property
    def enabled(self) -> bool:
        return self._cap > 0

    async def acquire(self) -> Optional[int]:
        """Reserve a slot, waiting in arrival order up to the timeout. Returns the slot token, None when the gate is disabled."""
        if not self.enabled:
            return None
        if self._active < self._cap:
            self._active += 1
            return self._claim()
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._waiters.append(fut)
        try:
            if self._timeout_s > 0:
                await asyncio.wait_for(asyncio.shield(fut), self._timeout_s)
            else:
                await fut
        except asyncio.TimeoutError:
            self._abandon(fut)
            raise SynthesisSaturatedError(
                f"Synthesis queue full: {self._cap} request(s) in flight, "
                f"waited {self._timeout_s:g}s"
            ) from None
        except BaseException:
            self._abandon(fut)
            raise
        return self._claim()

    def _claim(self) -> int:
        slot = self._next_slot
        self._next_slot += 1
        self._held.add(slot)
        return slot

    def _abandon(self, fut: asyncio.Future) -> None:
        """Drop a queued waiter, handing the slot back if it landed first."""
        if fut.done() and not fut.cancelled():
            self._transfer()
        else:
            fut.cancel()

    def release(self, slot: Optional[int]) -> None:
        """Give a slot back. Releasing a token that is not held is a no-op."""
        if slot is None or slot not in self._held:
            return
        self._held.discard(slot)
        self._transfer()

    def _transfer(self) -> None:
        while self._waiters:
            fut = self._waiters.popleft()
            if fut.done():
                continue  # waiter gave up before being woken
            fut.set_result(True)
            return  # slot transferred to the waiter
        self._active -= 1


class TTSService:
    """Text-to-speech service."""

    # Limit concurrent chunk processing
    _chunk_semaphore = asyncio.Semaphore(4)

    def __init__(self):
        """Initialize service."""
        self.model_manager: Optional[ModelManager] = None
        self._voice_manager = None
        self.synth_gate = _SynthGate(
            settings.max_concurrent_synthesis, settings.synthesis_queue_timeout_s
        )

    @classmethod
    async def create(cls) -> "TTSService":
        """Create and initialize TTSService instance."""
        service = cls()
        service.model_manager = await get_model_manager()
        service._voice_manager = await get_voice_manager()
        return service

    async def acquire_synth_slot(self) -> Optional[int]:
        """Reserve a synthesis slot, waiting in arrival order up to the queue timeout.

        Raises SynthesisSaturatedError on timeout. Hand the token to the
        generator that will synthesize, or release it when the request fails
        before synthesis starts.
        """
        return await self.synth_gate.acquire()

    def release_synth_slot(self, slot: Optional[int]) -> None:
        """Give a reserved slot back; idempotent, so handoff and cleanup can both release."""
        self.synth_gate.release(slot)

    def tie_synth_slot(self, stream: object, slot: Optional[int]) -> None:
        """Release `slot` once `stream` is garbage collected.

        A response dropped before its body starts (client gone, header send
        failed) never runs the stream, so the stream's own finally never
        releases. Release is idempotent, so a stream that did run is unaffected.
        """
        if slot is None:
            return
        loop = asyncio.get_running_loop()

        def release() -> None:
            # GC can fire on a worker thread; the gate is loop-only state
            with suppress(RuntimeError):  # loop closed at shutdown
                loop.call_soon_threadsafe(self.synth_gate.release, slot)

        weakref.finalize(stream, release).atexit = False

    async def _process_chunk(
        self,
        chunk_text: str,
        tokens: List[int],
        voice_name: str,
        voice_path: str,
        speed: float,
        writer: StreamingAudioWriter,
        output_format: Optional[str] = None,
        is_first: bool = False,
        is_last: bool = False,
        volume_multiplier: Optional[float] = 1.0,
        normalizer: Optional[AudioNormalizer] = None,
        lang_code: Optional[str] = None,
        return_timestamps: Optional[bool] = False,
        prefetched: Optional[asyncio.Task] = None,
    ) -> AsyncGenerator[AudioChunk, None]:
        """Process tokens into audio.

        `prefetched` is a _synthesize task already running for this chunk.
        """
        # the prefetch task holds the slot; holding one here too while awaiting
        # it would deadlock once every slot waits on its own prefetch
        async with nullcontext() if prefetched else self._chunk_semaphore:
            # Handle stream finalization
            if is_last:
                # Skip format conversion for raw audio mode
                if not output_format:
                    yield AudioChunk(np.array([], dtype=np.int16), output=b"")
                    return
                chunk_data = await AudioService.convert_audio(
                    AudioChunk(
                        np.array([], dtype=np.float32)
                    ),  # Dummy data for type checking
                    output_format,
                    writer,
                    speed,
                    "",
                    normalizer=normalizer,
                    is_last_chunk=True,
                )
                yield chunk_data
                return

            # Skip empty chunks
            if not tokens and not chunk_text:
                return

            await self.model_manager.ensure_backend()
            backend = self.model_manager.get_backend()

            # Generate audio using pre-warmed model
            if isinstance(backend, KokoroV1):
                chunk_index = 0
                if prefetched is not None:
                    source = _replay(await prefetched)
                else:
                    source = self.model_manager.generate(
                        chunk_text,
                        (voice_name, voice_path),
                        speed=speed,
                        lang_code=lang_code,
                        return_timestamps=return_timestamps,
                    )
                async for chunk_data in source:
                    chunk_data.audio *= volume_multiplier
                    # For streaming, convert to bytes
                    if output_format:
                        chunk_data = await AudioService.convert_audio(
                            chunk_data,
                            output_format,
                            writer,
                            speed,
                            chunk_text,
                            is_last_chunk=is_last,
                            normalizer=normalizer,
                        )
                        yield chunk_data
                    else:
                        chunk_data = AudioService.trim_audio(
                            chunk_data, chunk_text, speed, is_last, normalizer
                        )
                        yield chunk_data
                    chunk_index += 1
            else:
                # For legacy backends, load voice tensor
                voice_tensor = await self._voice_manager.load_voice(
                    voice_name, device=backend.device
                )
                chunk_data = await self.model_manager.generate(
                    tokens,
                    voice_tensor,
                    speed=speed,
                    return_timestamps=return_timestamps,
                )

                if chunk_data.audio is None:
                    logger.error("Model generated None for audio chunk")
                    return

                if len(chunk_data.audio) == 0:
                    logger.error("Model generated empty audio chunk")
                    return

                chunk_data.audio *= volume_multiplier

                # For streaming, convert to bytes
                if output_format:
                    chunk_data = await AudioService.convert_audio(
                        chunk_data,
                        output_format,
                        writer,
                        speed,
                        chunk_text,
                        normalizer=normalizer,
                        is_last_chunk=is_last,
                    )
                    yield chunk_data
                else:
                    trimmed = AudioService.trim_audio(
                        chunk_data, chunk_text, speed, is_last, normalizer
                    )
                    yield trimmed

    async def _load_voice_from_path(self, path: str, weight: float):
        # Check if the path is None and raise a ValueError if it is not
        if not path:
            raise ValueError(f"Voice not found at path: {path}")

        logger.debug(f"Loading voice tensor from path: {path}")
        return torch.load(path, map_location="cpu", weights_only=True) * weight

    async def get_voices_path(self, voice: str) -> Tuple[str, str]:
        """Get voice path, handling combined voices.

        Args:
            voice: Voice name or combined voice names (e.g., 'af_jadzia+af_jessica')

        Returns:
            Tuple of (voice name to use, voice path to use)

        Raises:
            RuntimeError: If voice not found
        """
        try:
            # Split the voice on + and - and ensure that they get added to the list eg: hi+bob = ["hi","+","bob"]
            split_voice = re.split(r"([-+])", voice)

            # If it is only once voice there is no point in loading it up, doing nothing with it, then saving it
            if len(split_voice) == 1:
                # Since its a single voice the only time that the weight would matter is if voice_weight_normalization is off
                has_weight = "(" in voice and ")" in voice
                if not has_weight or settings.voice_weight_normalization:
                    voice_name = voice.split("(")[0].strip() if has_weight else voice
                    path = await self._voice_manager.get_voice_path(voice_name)
                    if not path:
                        raise RuntimeError(f"Voice not found: {voice_name}")
                    logger.debug(f"Using single voice path: {path}")
                    return voice_name, path

            total_weight = 0

            for voice_index in range(0, len(split_voice), 2):
                voice_object = split_voice[voice_index]

                if "(" in voice_object and ")" in voice_object:
                    voice_name = voice_object.split("(")[0].strip()
                    voice_weight = float(voice_object.split("(")[1].split(")")[0])
                else:
                    voice_name = voice_object
                    voice_weight = 1

                total_weight += voice_weight
                split_voice[voice_index] = (voice_name, voice_weight)

            # If voice_weight_normalization is false prevent normalizing the weights by setting the total_weight to 1 so it divides each weight by 1
            if settings.voice_weight_normalization == False:
                total_weight = 1

            # Load the first voice as the starting point for voices to be combined onto
            path = await self._voice_manager.get_voice_path(split_voice[0][0])
            combined_tensor = await self._load_voice_from_path(
                path, split_voice[0][1] / total_weight
            )

            # Loop through each + or - in split_voice so they can be applied to combined voice
            for operation_index in range(1, len(split_voice) - 1, 2):
                # Get the voice path of the voice 1 index ahead of the operator
                path = await self._voice_manager.get_voice_path(
                    split_voice[operation_index + 1][0]
                )
                voice_tensor = await self._load_voice_from_path(
                    path, split_voice[operation_index + 1][1] / total_weight
                )

                # Either add or subtract the voice from the current combined voice
                if split_voice[operation_index] == "+":
                    combined_tensor += voice_tensor
                else:
                    combined_tensor -= voice_tensor

            # Named by digest so the expression never becomes a path, and pruned so
            # distinct mixes can't fill the disk
            mix_dir = os.path.join(tempfile.gettempdir(), "kokoro_voice_mixes")
            os.makedirs(mix_dir, exist_ok=True)
            digest = hashlib.sha256(voice.encode()).hexdigest()[:32]
            combined_path = os.path.join(mix_dir, f"{digest}.pt")
            logger.debug(f"Saving combined voice to: {combined_path}")
            torch.save(combined_tensor, combined_path)
            with suppress(OSError):
                _prune_oldest(mix_dir, VOICE_CACHE_SIZE)
            return voice, combined_path
        except Exception as e:
            logger.error(f"Failed to get voice path: {e}")
            raise

    async def _split_multi_voice(
        self,
        text: str,
        voice: str,
        lang_code: Optional[str],
        normalization_options: Optional[NormalizationOptions],
        allow_voice_tags: bool = False,
    ) -> AsyncGenerator[
        Tuple[str, str, str, float, str, List[int], Optional[float]], None
    ]:
        """Chunk text across [voice:...] and [rate:...] segments.

        Yields (voice_name, voice_path, lang_code, rate, chunk_text, tokens, pause_s).
        Each distinct speaker is resolved once per request; the backend then
        caches its tensor and pipeline, so switching voices between chunks costs
        no extra model work.

        With allow_voice_tags off the text is one segment on the request voice,
        so a bracketed word is spoken rather than read as a speaker change.
        """
        resolved: Dict[str, Tuple[str, str]] = {}
        normalization_options = normalization_options or NormalizationOptions()
        segments = (
            split_by_voice(text, voice) if allow_voice_tags else [(voice, 1.0, text)]
        )

        for segment_voice, segment_rate, segment_text in segments:
            if segment_voice not in resolved:
                resolved[segment_voice] = await self.get_voices_path(segment_voice)
            voice_name, voice_path = resolved[segment_voice]

            # request lang_code wins, then default_voice_code setting, else each speaker gets the pipeline their prefix implies
            segment_lang = (
                lang_code or settings.default_voice_code or segment_voice[:1].lower()
            )
            logger.debug(
                f"Using voice path '{voice_path}' with lang_code '{segment_lang}'"
            )

            async for chunk_text, tokens, pause_duration_s in smart_split(
                segment_text,
                lang_code=segment_lang,
                normalization_options=normalization_options,
            ):
                yield (
                    voice_name,
                    voice_path,
                    segment_lang,
                    segment_rate,
                    chunk_text,
                    tokens,
                    pause_duration_s,
                )

    async def _synthesize(
        self,
        chunk_text: str,
        voice_name: str,
        voice_path: str,
        speed: float,
        lang_code: Optional[str],
        return_timestamps: bool,
        after: Optional[asyncio.Task] = None,
    ) -> List[AudioChunk]:
        # Starting before the previous chunk's pipeline is exhausted would park
        # its final next() on the inference lock behind this whole forward pass
        if after is not None:
            await asyncio.wait([after])
        async with self._chunk_semaphore:
            return [
                chunk
                async for chunk in self.model_manager.generate(
                    chunk_text,
                    (voice_name, voice_path),
                    speed=speed,
                    lang_code=lang_code,
                    return_timestamps=return_timestamps,
                )
            ]

    async def _lookahead(self, items, speed: float, return_timestamps: bool):
        """Yield split items with their synthesis started one item early.

        The model runs chunk N+1 while the caller post-processes and encodes
        chunk N. Each item gains a trailing task, None for pauses.
        """
        prefetch = isinstance(self.model_manager.get_backend(), KokoroV1)
        pending = None
        task = None
        previous = None
        try:
            async for item in items:
                voice_name, voice_path, lang, rate, chunk_text, tokens, pause = item
                task = None
                if (
                    prefetch
                    and not (pause and pause > 0)
                    and (tokens or chunk_text.strip())
                ):
                    task = asyncio.create_task(
                        self._synthesize(
                            chunk_text,
                            voice_name,
                            voice_path,
                            clamp_rate(speed * rate),
                            lang,
                            return_timestamps,
                            after=previous,
                        )
                    )
                    previous = task
                if pending is not None:
                    yield pending
                pending = (*item, task)
            if pending is not None:
                yield pending
        finally:
            # a closed stream leaves at most the yielded item's and the next item's
            # tasks; gather also retrieves a failure nobody awaited
            stale = {t for t in (pending[-1] if pending else None, task) if t}
            for t in stale:
                t.cancel()
            await asyncio.gather(*stale, return_exceptions=True)

    async def generate_audio_stream(
        self,
        text: str,
        voice: str,
        writer: StreamingAudioWriter,
        speed: float = 1.0,
        output_format: str = "wav",
        lang_code: Optional[str] = None,
        volume_multiplier: Optional[float] = 1.0,
        normalization_options: Optional[NormalizationOptions] = NormalizationOptions(),
        return_timestamps: Optional[bool] = False,
        allow_voice_tags: bool = False,
        timings: Optional[List[dict]] = None,
        silence_unspoken: bool = True,
        slot: Optional[int] = None,
    ) -> AsyncGenerator[AudioChunk, None]:
        """Generate and stream audio chunks.

        `slot` is a slot pre-acquired with acquire_synth_slot, which the
        stream releases when it ends. Without one the stream acquires its
        own, waiting up to the queue timeout.
        """
        stream_normalizer = AudioNormalizer()
        chunk_index = 0
        current_offset = 0.0
        held_slot = slot
        if held_slot is None:
            held_slot = await self.synth_gate.acquire()
        items = None
        try:
            # backstop for direct callers; routers check pre-stream for a clean 400
            check_pause_budget(text)
            await self.model_manager.ensure_backend()
            voice_name, voice_path, pipeline_lang_code = voice, None, lang_code
            items = self._lookahead(
                self._split_multi_voice(
                    text, voice, lang_code, normalization_options, allow_voice_tags
                ),
                speed,
                return_timestamps,
            )

            # Process text in chunks with smart splitting, handling voice and pause tags
            async for (
                voice_name,
                voice_path,
                pipeline_lang_code,
                segment_rate,
                chunk_text,
                tokens,
                pause_duration_s,
                prefetched,
            ) in items:
                if pause_duration_s is not None and pause_duration_s > 0:
                    # --- Handle Pause Chunk ---
                    try:
                        logger.debug(f"Generating {pause_duration_s}s silence chunk")
                        silence_samples = int(
                            pause_duration_s * 24000
                        )  # 24kHz sample rate
                        # Create proper silence as int16 zeros to avoid normalization artifacts
                        silence_audio = np.zeros(silence_samples, dtype=np.int16)
                        pause_chunk = AudioChunk(
                            audio=silence_audio, word_timestamps=[]
                        )  # Empty timestamps for silence

                        # Format and yield the silence chunk
                        if output_format:
                            formatted_pause_chunk = await AudioService.convert_audio(
                                pause_chunk,
                                output_format,
                                writer,
                                speed=speed,
                                chunk_text="",
                                is_last_chunk=False,
                                trim_audio=False,
                                normalizer=stream_normalizer,
                            )
                            if formatted_pause_chunk.output:
                                yield formatted_pause_chunk
                        else:  # Raw audio mode
                            # For raw audio mode, silence is already in the correct format (int16)
                            # Skip normalization to avoid any potential artifacts
                            if len(pause_chunk.audio) > 0:
                                yield pause_chunk

                        # Update offset based on silence duration
                        current_offset += pause_duration_s
                        chunk_index += 1  # Count pause as a yielded chunk
                        if timings is not None:
                            timings.append(
                                {
                                    "text": "",
                                    "start": round(
                                        current_offset - pause_duration_s, 3
                                    ),
                                    "end": round(current_offset, 3),
                                }
                            )

                    except Exception as e:
                        logger.error(f"Failed to process pause chunk: {str(e)}")
                        continue

                elif (
                    tokens or chunk_text.strip()
                ):  # Process if there are tokens OR non-whitespace text
                    # --- Handle Text Chunk ---
                    chunk_start_offset = current_offset
                    # Process audio for chunk
                    async for chunk_data in self._process_chunk(
                        chunk_text,  # Pass text for Kokoro V1
                        tokens,  # Pass tokens for legacy backends
                        voice_name,  # Pass voice name
                        voice_path,  # Pass voice path
                        clamp_rate(speed * segment_rate),
                        writer,
                        output_format,
                        is_first=(chunk_index == 0),
                        volume_multiplier=volume_multiplier,
                        is_last=False,  # We'll update the last chunk later
                        normalizer=stream_normalizer,
                        lang_code=pipeline_lang_code,  # Pass lang_code
                        return_timestamps=return_timestamps,
                        prefetched=prefetched,
                    ):
                        if chunk_data.word_timestamps is not None:
                            for timestamp in chunk_data.word_timestamps:
                                timestamp.start_time += current_offset
                                timestamp.end_time += current_offset
                                if allow_voice_tags:
                                    timestamp.voice = voice_name

                        # Update offset based on the actual duration of the generated audio chunk
                        chunk_duration = 0
                        if chunk_data.audio is not None and len(chunk_data.audio) > 0:
                            chunk_duration = len(chunk_data.audio) / 24000
                            current_offset += chunk_duration

                        # Yield the processed chunk (either formatted or raw)
                        if chunk_data.output is not None:
                            yield chunk_data
                        elif chunk_data.audio is not None and len(chunk_data.audio) > 0:
                            yield chunk_data
                        else:
                            logger.warning(
                                f"No audio generated for chunk: '{chunk_text[:100]}...'"
                            )

                    chunk_index += 1  # Increment chunk index after processing text
                    if timings is not None and current_offset > chunk_start_offset:
                        entry = {
                            "text": chunk_text,
                            "start": round(chunk_start_offset, 3),
                            "end": round(current_offset, 3),
                        }
                        if allow_voice_tags:
                            entry["voice"] = voice_name
                        timings.append(entry)

            if (
                silence_unspoken
                and current_offset == 0
                and settings.unspoken_input_pause_s > 0
            ):
                silence_chunk = AudioChunk(
                    audio=np.zeros(
                        int(settings.unspoken_input_pause_s * 24000), dtype=np.int16
                    ),
                    word_timestamps=[],
                )
                if output_format:
                    silence_chunk = await AudioService.convert_audio(
                        silence_chunk,
                        output_format,
                        writer,
                        speed=speed,
                        chunk_text="",
                        is_last_chunk=False,
                        trim_audio=False,
                        normalizer=stream_normalizer,
                    )
                yield silence_chunk
                chunk_index += 1

            # Only finalize if we successfully processed at least one chunk
            if chunk_index > 0:
                # Empty tokens list to finalize audio
                async for chunk_data in self._process_chunk(
                    "",  # Empty text
                    [],  # Empty tokens
                    voice_name,
                    voice_path,
                    speed,
                    writer,
                    output_format,
                    is_first=False,
                    is_last=True,  # Signal this is the last chunk
                    volume_multiplier=volume_multiplier,
                    normalizer=stream_normalizer,
                    lang_code=pipeline_lang_code,  # Pass lang_code
                ):
                    if chunk_data.output is not None:
                        yield chunk_data

        except Exception as e:
            logger.error(f"Error in phoneme audio generation: {str(e)}")
            raise e
        finally:
            # async for leaves an abandoned generator suspended until GC, which
            # would keep its prefetch synthesizing after the slot is released
            if items is not None:
                await items.aclose()
            self.synth_gate.release(held_slot)

    async def generate_audio(
        self,
        text: str,
        voice: str,
        writer: StreamingAudioWriter,
        speed: float = 1.0,
        return_timestamps: bool = False,
        volume_multiplier: Optional[float] = 1.0,
        normalization_options: Optional[NormalizationOptions] = NormalizationOptions(),
        lang_code: Optional[str] = None,
        allow_voice_tags: bool = False,
        output_format: str = "wav",
    ) -> AudioChunk:
        """Generate complete audio for text, encoding chunks as they arrive."""
        output_parts = []
        word_timestamps = []

        try:
            async for audio_stream_data in self.generate_audio_stream(
                text,
                voice,
                writer,
                speed=speed,
                volume_multiplier=volume_multiplier,
                normalization_options=normalization_options,
                return_timestamps=return_timestamps,
                lang_code=lang_code,
                output_format=output_format,
                allow_voice_tags=allow_voice_tags,
            ):
                if audio_stream_data.output:
                    output_parts.append(audio_stream_data.output)
                if audio_stream_data.word_timestamps:
                    word_timestamps += audio_stream_data.word_timestamps

            if not output_parts:
                raise ValueError("Input contains no speakable text")

            output = b"".join(output_parts)
            if output_format == "wav":
                output = set_wav_sizes(output)
            return AudioChunk(np.array([], dtype=np.int16), word_timestamps, output)
        except Exception as e:
            logger.error(f"Error in audio generation: {str(e)}")
            raise

    async def list_voices(self) -> List[str]:
        """List available voices."""
        return await self._voice_manager.list_voices()

    async def generate_from_phonemes(
        self,
        phonemes: str,
        voice: str,
        speed: float = 1.0,
        lang_code: Optional[str] = None,
        slot: Optional[int] = None,
    ) -> Tuple[np.ndarray, float]:
        """Generate audio directly from phonemes.

        Args:
            phonemes: Phonemes in Kokoro format
            voice: Voice name
            speed: Speed multiplier
            lang_code: Optional language code override
            slot: Pre-acquired synthesis slot; acquired here when absent

        Returns:
            Tuple of (audio array, processing time)
        """
        start_time = time.time()
        held_slot = slot
        if held_slot is None:
            held_slot = await self.synth_gate.acquire()
        try:
            async with self.model_manager.hold():
                await self.model_manager.ensure_backend()
                backend = self.model_manager.get_backend()
                voice_name, voice_path = await self.get_voices_path(voice)

                if isinstance(backend, KokoroV1):
                    # For Kokoro V1, use generate_from_tokens with raw phonemes
                    result = None
                    pipeline_lang_code = (
                        lang_code or settings.default_voice_code or voice[:1].lower()
                    )
                    logger.info(
                        f"Using lang_code '{pipeline_lang_code}' for voice '{voice_name}' in phoneme pipeline"
                    )

                    try:
                        # Use backend's pipeline management
                        for r in backend._get_pipeline(
                            pipeline_lang_code
                        ).generate_from_tokens(
                            tokens=phonemes,  # Pass raw phonemes string
                            voice=voice_path,
                            speed=speed,
                        ):
                            if r.audio is not None:
                                result = r
                                break
                    except Exception as e:
                        logger.error(f"Failed to generate from phonemes: {e}")
                        raise RuntimeError(f"Phoneme generation failed: {e}")

                    if result is None or result.audio is None:
                        raise ValueError("No audio generated")

                    processing_time = time.time() - start_time
                    return result.audio.numpy(), processing_time
                else:
                    raise ValueError(
                        "Phoneme generation only supported with Kokoro V1 backend"
                    )

        except Exception as e:
            logger.error(f"Error in phoneme audio generation: {str(e)}")
            raise
        finally:
            self.synth_gate.release(held_slot)
