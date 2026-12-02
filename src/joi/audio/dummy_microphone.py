import asyncio
from typing import Protocol


class SpeechSynthesizer(Protocol):
    async def synthesize(self, text: str) -> tuple[bytes, int]: ...


class DummyMicrophone:
    """AudioSource that prompts for typed text and synthesizes speech bytes for STT testing."""

    def __init__(self, synthesizer: SpeechSynthesizer, sample_rate: int = 24000) -> None:
        self._synthesizer = synthesizer
        self.sample_rate = sample_rate

    async def record(
        self,
        duration: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bytes, int]:
        if cancel_event is not None and cancel_event.is_set():
            return b"", self.sample_rate

        text = await asyncio.to_thread(input, "You (type to speak): ")
        cleaned = text.strip()
        if not cleaned:
            return b"", self.sample_rate

        return await self._synthesizer.synthesize(cleaned)
