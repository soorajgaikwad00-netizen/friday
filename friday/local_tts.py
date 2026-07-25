"""
Edge TTS – Local, free TTS adapter for LiveKit Agents
======================================================
Wraps Microsoft Edge TTS (no API key needed, no cloud dependency)
as a LiveKit-compatible TTS plugin.
"""

from __future__ import annotations

import asyncio
import subprocess
import uuid
from dataclasses import dataclass, replace

from livekit.agents import (
    APIConnectOptions,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

import edge_tts

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SAMPLE_RATE = 24000
NUM_CHANNELS = 1
BYTES_PER_SAMPLE = 2  # s16le

DEFAULT_VOICE = "en-GB-SoniaNeural"  # Crisp British female voice
DEFAULT_RATE = "+0%"
DEFAULT_VOLUME = "+0%"
DEFAULT_PITCH = "+0Hz"

# Cache ffmpeg path once
_FFMPEG_PATH: str | None = None


def _find_ffmpeg() -> str:
    global _FFMPEG_PATH
    if _FFMPEG_PATH is not None:
        return _FFMPEG_PATH
    import shutil
    _FFMPEG_PATH = shutil.which("ffmpeg") or "ffmpeg"
    return _FFMPEG_PATH


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

@dataclass
class EdgeTTSOptions:
    voice: str
    rate: str
    volume: str
    pitch: str
    sample_rate: int


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------

class TTS(tts.TTS):
    def __init__(
        self,
        *,
        voice: str = DEFAULT_VOICE,
        rate: str = DEFAULT_RATE,
        volume: str = DEFAULT_VOLUME,
        pitch: str = DEFAULT_PITCH,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),  # edge-tts isn't truly streaming
            sample_rate=sample_rate,
            num_channels=NUM_CHANNELS,
        )
        self._opts = EdgeTTSOptions(
            voice=voice,
            rate=rate,
            volume=volume,
            pitch=pitch,
            sample_rate=sample_rate,
        )

    @property
    def provider(self) -> str:
        return "Edge TTS (local, free)"

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, opts=self._opts)

    def stream(
        self,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.SynthesizeStream:
        raise NotImplementedError("Edge TTS does not support streaming synthesis")


# ---------------------------------------------------------------------------
# ChunkedStream (non-streaming synthesis — edge-tts generates the whole audio)
# ---------------------------------------------------------------------------

class ChunkedStream(tts.ChunkedStream):
    def __init__(
        self,
        *,
        tts: TTS,
        input_text: str,
        opts: EdgeTTSOptions,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._opts = replace(opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )

        try:
            communicate = edge_tts.Communicate(
                text=self._input_text,
                voice=self._opts.voice,
                rate=self._opts.rate,
                volume=self._opts.volume,
                pitch=self._opts.pitch,
            )

            # Pipe edge-tts MP3 output → ffmpeg → raw PCM
            ffmpeg_path = _find_ffmpeg()
            ffmpeg_cmd = [
                ffmpeg_path,
                "-hide_banner",
                "-loglevel", "error",
                "-i", "pipe:0",
                "-f", "s16le",
                "-acodec", "pcm_s16le",
                "-ar", str(self._opts.sample_rate),
                "-ac", str(NUM_CHANNELS),
                "pipe:1",
            ]

            proc = await asyncio.create_subprocess_exec(
                *ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            async def _feed_ffmpeg() -> None:
                """Stream edge-tts MP3 chunks into ffmpeg's stdin."""
                try:
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            assert proc.stdin is not None
                            proc.stdin.write(chunk["data"])
                    if proc.stdin:
                        await proc.stdin.drain()
                        proc.stdin.close()
                except Exception:
                    if proc.stdin and not proc.stdin.is_closing():
                        proc.stdin.close()

            async def _read_pcm() -> None:
                """Read decoded PCM data from ffmpeg's stdout and push to emitter."""
                assert proc.stdout is not None
                while True:
                    data = await proc.stdout.read(8192)
                    if not data:
                        break
                    output_emitter.push(data)

            await asyncio.gather(_feed_ffmpeg(), _read_pcm())
            await proc.wait()

        except Exception as e:
            raise RuntimeError(f"Edge TTS synthesis failed: {e}") from e
