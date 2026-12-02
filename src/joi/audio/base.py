import asyncio
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class AudioSource(Protocol):
    """Protocol for capturing audio input (e.g., microphone, stream, file, or mock)."""

    async def record(
        self,
        duration: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bytes, int]:
        """Record audio input and return (pcm_bytes, sample_rate).

        Args:
            duration: Maximum seconds to record (None for until silence/manual stop).
            cancel_event: Optional event to abort recording early.

        Returns:
            Tuple of (raw PCM int16 bytes, sample_rate).
        """
        ...


@runtime_checkable
class AudioSink(Protocol):
    """Protocol for audio playback (e.g., speaker, WebSocket downlink, mock buffer)."""

    async def play(
        self,
        audio: bytes | np.ndarray,
        sample_rate: int = 24000,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        """Play an audio chunk out, aborting immediately if cancel_event is set.

        Args:
            audio: Raw PCM bytes or NumPy array.
            sample_rate: Sample rate of the audio (default 24000 for Kokoro).
            cancel_event: Optional event to abort playback early (barge-in).
        """
        ...

    def stop(self) -> None:
        """Immediately stop any current audio playback."""
        ...
