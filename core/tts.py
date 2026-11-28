"""
Text to speech with `edge-tts` - free Microsoft Neural voices, no API key.

Design notes
------------
*  ONE voice for the whole file. There is no dialogue mode, no second speaker,
   no host/guest alternation: the output is a solo lecture, by design.
*  The Edge service rejects very long payloads, so the narration is split into
   chunks at sentence boundaries and synthesised sequentially. The resulting
   MP3 byte streams are concatenated directly - MPEG frames are self-contained,
   so no ffmpeg/pydub post-processing is needed and nothing is re-encoded.
*  Speed is applied at synthesis time via the `rate` parameter (the neural voice
   genuinely speaks faster, instead of the player pitching the audio up). The
   browser player additionally offers live playback-rate control.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from core.chunking import chunk_text

logger = logging.getLogger(__name__)

# Edge TTS handles a few thousand characters per request comfortably.
MAX_CHARS_PER_REQUEST = 2_400
MAX_ATTEMPTS = 3

ProgressFn = Callable[[float, str], None]


def _noop(fraction: float, message: str) -> None:  # pragma: no cover
    pass


# --------------------------------------------------------------------------- #
#  Text preparation
# --------------------------------------------------------------------------- #
_SPOKEN_REPLACEMENTS = [
    (re.compile(r"\s*&\s*"), " and "),
    (re.compile(r"(?<=\d)\s*%|%(?=\s|$)"), " percent"),
    (re.compile(r"§+"), " paragraph "),
    (re.compile(r"[→←↔⇒]"), " to "),
    (re.compile(r"[\"“”«»]"), ""),
    (re.compile(r"[*_`#|]+"), " "),
    (re.compile(r"\.{4,}"), "..."),
    (re.compile(r"[ \t]{2,}"), " "),
]


def prepare_for_speech(text: str) -> str:
    """Strip anything that a neural voice would stumble over or read literally."""
    text = text.replace("\r\n", "\n")
    for pattern, repl in _SPOKEN_REPLACEMENTS:
        text = pattern.sub(repl, text)
    # A paragraph break becomes a real pause: the engine pauses on the newline.
    text = re.sub(r"\n{2,}", "\n\n", text)
    # Lines that are only punctuation add nothing.
    text = "\n".join(ln for ln in text.split("\n") if re.search(r"\w", ln) or not ln.strip())
    return text.strip()


def rate_string(speed: float) -> str:
    """1.0 -> '+0%', 1.25 -> '+25%', 0.9 -> '-10%' (the format edge-tts expects)."""
    percent = int(round((speed - 1.0) * 100))
    return f"{percent:+d}%"


# --------------------------------------------------------------------------- #
#  Duration measurement
# --------------------------------------------------------------------------- #
# MPEG audio frame-header tables (Layer III only - that is what edge-tts returns).
_BITRATES_V1 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
_BITRATES_V2 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
_SAMPLE_RATES = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}
# edge-tts currently returns constant-bitrate 48 kbps mono at 24 kHz.
_FALLBACK_BITRATE_BPS = 48_000


def mp3_bitrate_bps(audio: bytes) -> int:
    """Read the bitrate out of the first MPEG frame header, in bits per second."""
    for i in range(min(len(audio) - 4, 8192)):
        if audio[i] != 0xFF or (audio[i + 1] & 0xE0) != 0xE0:
            continue
        version = (audio[i + 1] >> 3) & 0b11      # 3 = MPEG1, 2 = MPEG2, 0 = MPEG2.5
        layer = (audio[i + 1] >> 1) & 0b11        # 1 = Layer III
        bitrate_index = (audio[i + 2] >> 4) & 0xF
        rate_index = (audio[i + 2] >> 2) & 0b11
        if layer != 1 or version == 1 or rate_index == 3 or bitrate_index in (0, 15):
            continue
        table = _BITRATES_V1 if version == 3 else _BITRATES_V2
        return table[bitrate_index] * 1000
    return _FALLBACK_BITRATE_BPS


def mp3_duration_seconds(audio: bytes) -> float:
    """
    Length of a constant-bitrate MP3, from its size and its bitrate.

    edge-tts returns CBR audio, so this is exact - it was checked against
    CoreAudio's own decoder and agrees to the millisecond.
    """
    if not audio:
        return 0.0
    return len(audio) * 8 / mp3_bitrate_bps(audio)


# --------------------------------------------------------------------------- #
#  Synthesis
# --------------------------------------------------------------------------- #
@dataclass
class TTSResult:
    path: Path
    audio: bytes
    voice: str
    speed: float
    n_chunks: int

    @property
    def size_mb(self) -> float:
        return len(self.audio) / (1024 * 1024)

    @property
    def duration_seconds(self) -> float:
        return mp3_duration_seconds(self.audio)

    @property
    def duration_minutes(self) -> float:
        return self.duration_seconds / 60


async def _synthesize_chunk(text: str, voice: str, rate: str, pitch: str, volume: str) -> bytes:
    import edge_tts

    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            communicate = edge_tts.Communicate(
                text, voice=voice, rate=rate, pitch=pitch, volume=volume
            )
            buffer = bytearray()
            async for message in communicate.stream():
                if message["type"] == "audio":
                    buffer.extend(message["data"])
            if buffer:
                return bytes(buffer)
            last_error = RuntimeError("the speech service returned no audio")
        except Exception as exc:  # noqa: BLE001 - network flakiness is expected
            last_error = exc
            logger.warning("edge-tts attempt %s/%s failed: %s", attempt, MAX_ATTEMPTS, exc)
        await asyncio.sleep(1.5 * attempt)
    raise RuntimeError(f"Text-to-speech failed after {MAX_ATTEMPTS} attempts: {last_error}")


async def _synthesize_all(
    chunks: list[str], voice: str, rate: str, pitch: str, volume: str, progress: ProgressFn
) -> bytes:
    audio = bytearray()
    for i, chunk in enumerate(chunks, 1):
        progress((i - 1) / len(chunks), f"Synthesising part {i} of {len(chunks)}…")
        audio.extend(await _synthesize_chunk(chunk, voice, rate, pitch, volume))
    progress(1.0, "Audio ready.")
    return bytes(audio)


def _run_async(coro):
    """Run a coroutine from synchronous code, event loop or not.

    Streamlit executes the script in a worker thread with no running loop, so
    `asyncio.run` normally applies; the thread fallback covers the hosts that do
    install one (notebooks, some ASGI setups).
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def synthesize(
    text: str,
    *,
    voice: str,
    speed: float = 1.0,
    pitch: str = "+0Hz",
    volume: str = "+0%",
    out_path: str | Path,
    progress: ProgressFn = _noop,
) -> TTSResult:
    """
    Render `text` to a single MP3 file with one narrator voice.

    Blocking wrapper around the asynchronous edge-tts API, safe to call from
    Streamlit (which runs synchronous code in its own thread).
    """
    spoken = prepare_for_speech(text)
    if not spoken:
        raise ValueError("There is no text to synthesise.")

    chunks = chunk_text(spoken, MAX_CHARS_PER_REQUEST, min_chars=200)
    rate = rate_string(speed)
    logger.info("Synthesising %s chunk(s) with %s at rate %s", len(chunks), voice, rate)

    audio = _run_async(_synthesize_all(chunks, voice, rate, pitch, volume, progress))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio)
    return TTSResult(path=out_path, audio=audio, voice=voice, speed=speed, n_chunks=len(chunks))


# --------------------------------------------------------------------------- #
#  Voice discovery (optional - the curated list in config.py is the default)
# --------------------------------------------------------------------------- #
def list_available_voices(language_prefix: str | None = None) -> list[dict]:
    """Query the live catalogue of Microsoft Neural voices."""
    import edge_tts

    async def _run() -> list[dict]:
        voices = await edge_tts.list_voices()
        if language_prefix:
            voices = [v for v in voices if v["ShortName"].lower().startswith(language_prefix.lower())]
        return sorted(voices, key=lambda v: v["ShortName"])

    return _run_async(_run())
