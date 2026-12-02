import asyncio
import os

import kokoro_onnx
import numpy as np
import soundfile as sf

from joi.parser.chunker import has_speakable_text, split_long_text

KOKORO_MODELS_DIR = "models"
KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
KOKORO_SAMPLE_RATE = 24000
PCM16_MAX = 32767
PCM16_MIN = -32768


class KokoroTTS:
    def __init__(self, models_dir: str = KOKORO_MODELS_DIR):
        self._load_model(models_dir)

    async def synthesize(self, text: str, voice: str = "af_heart", speed: float = 1.0) -> tuple[bytes, int]:
        return await asyncio.to_thread(self._run_inference, text, voice, speed)

    def _load_model(self, models_dir: str) -> None:
        model_path = os.path.join(models_dir, KOKORO_MODEL_FILE)
        voices_path = os.path.join(models_dir, KOKORO_VOICES_FILE)
        self.model = kokoro_onnx.Kokoro(model_path, voices_path)

    def _run_inference(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        if not has_speakable_text(text):
            return b"", KOKORO_SAMPLE_RATE

        pcm_chunks: list[np.ndarray] = []
        out_sample_rate = KOKORO_SAMPLE_RATE

        for chunk in split_long_text(text):
            sample, sample_rate = self.model.create(chunk, voice, speed)
            if sample is None or len(sample) == 0:
                continue
            if sample_rate:
                out_sample_rate = sample_rate
            pcm = (np.asarray(sample) * PCM16_MAX).clip(PCM16_MIN, PCM16_MAX).astype(np.int16)
            pcm_chunks.append(pcm)

        if not pcm_chunks:
            return b"", out_sample_rate

        combined = np.concatenate(pcm_chunks) if len(pcm_chunks) > 1 else pcm_chunks[0]
        return combined.tobytes(), out_sample_rate



async def main():
    tts = KokoroTTS()
    text = "Hello! I am Joi, your personal AI companion.!"
    audio, sample_rate = await tts.synthesize(text)
    audio_data = np.frombuffer(audio, dtype=np.int16)
    sf.write("output.wav", audio_data, sample_rate)
    print("Success! Created output.wav")

if __name__ == "__main__":
    asyncio.run(main())