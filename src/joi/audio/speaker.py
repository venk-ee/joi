import asyncio

import numpy as np
import sounddevice as sd


class HardwareSpeaker:
    def __init__(self, sample_rate: int = 24000, channels: int = 1):
        self.sample_rate = sample_rate
        self.channels = channels

    async def play(
        self,
        audio: bytes | np.ndarray,
        sample_rate: int | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        audio_array = np.frombuffer(audio, dtype=np.int16) if isinstance(audio, bytes) else audio

        if len(audio_array) == 0:
            return

        if (
            audio_array.ndim == 1
            and self.channels > 1
            and audio_array.size % self.channels == 0
        ):
            audio_array = audio_array.reshape(-1, self.channels)

        sd.play(audio_array, samplerate=sample_rate or self.sample_rate)

        while sd.get_stream().active:
            if cancel_event is not None and cancel_event.is_set():
                self.stop()
                return

            await asyncio.sleep(0.05)

    def stop(self) -> None:
        sd.stop()


if __name__ == "__main__":
    async def main():
        speaker = HardwareSpeaker()
        sample_rate = 24000
        t = np.arange(sample_rate) / sample_rate
        tone = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)
        await speaker.play(tone, sample_rate=sample_rate)
        print("Played audio")

    asyncio.run(main())