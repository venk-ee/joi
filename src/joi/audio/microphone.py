import asyncio
from asyncio import sleep

import numpy as np
import sounddevice as sd


class HardwareMicrophone:
    def __init__(self, sample_rate: int = 16000, chunk_size: int = 1024, channels: int = 1):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.channels = channels

    async def record(self, duration: float | None = None, cancel_event: asyncio.Event | None = None) -> tuple[bytes, int]:
        chunks: list[np.ndarray] = []

        def callback(indata: np.ndarray, frames: int, time_info: object, status: sd.CallbackFlags) -> None:
            chunks.append(indata.copy())

        stream_args = dict(callback=callback,
                           samplerate=self.sample_rate,
                           channels=self.channels,
                           blocksize=self.chunk_size,
                           dtype='int16')

        if duration or cancel_event is not None:
            with sd.InputStream(**stream_args):
                if duration:
                    await sleep(duration)
                else:
                    await cancel_event.wait()
        else:
            await asyncio.to_thread(input, "Press Enter to start recording...")
            with sd.InputStream(**stream_args):
                await asyncio.to_thread(input, "Recording... Press Enter to stop: ")

        if not chunks:
            return b'', self.sample_rate

        audio_data = np.concatenate(chunks, axis=0)
        return audio_data.tobytes(), self.sample_rate


if __name__ == "__main__":
    async def main():
        mic = HardwareMicrophone()
        audio_data, sample_rate = await mic.record()
        print(f"Recorded {len(audio_data)} bytes at {sample_rate} Hz")
    
    asyncio.run(main())