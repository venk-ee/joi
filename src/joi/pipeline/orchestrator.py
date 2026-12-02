import asyncio

from joi.audio import AudioSink, AudioSource
from joi.llm import LLMClient
from joi.parser.chunker import SentenceChunker
from joi.speech import KokoroTTS
from joi.speech.stt import WhisperSTT


class PipelineOrchestrator:
    def __init__(self, source: AudioSource, sink: AudioSink, stt: WhisperSTT, llm: LLMClient, tts: KokoroTTS):
        self.source = source
        self.sink = sink
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.history: list[dict[str, str]] = []
        self._running = False

    async def run(self) -> None:
        self._running = True
        while self._running:
            await self.run_turn()

    async def stop(self) -> None:
        self._running = False
        self.sink.stop()

    async def run_turn(self) -> None:
        text = await self._listen()
        if not text:
            return
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        await asyncio.gather(
            self._stream_sentence(text, queue),
            self._play_response(queue),
        )

    async def _listen(self) -> str:
        audio, sample_rate = await self.source.record()
        if not audio:
            return ""
        text = await asyncio.to_thread(self.stt.transcribe, audio, sample_rate)
        return text.strip()

    async def _play_response(self, queue: asyncio.Queue[str | None]) -> None:
        while True:
            sentence = await queue.get()
            if sentence is None:
                break
            audio, sample_rate = await asyncio.to_thread(self.tts.synthesize, sentence)
            if audio:
                await self.sink.play(audio, sample_rate)

    async def _stream_sentence(self, text: str, queue: asyncio.Queue[str | None]) -> None:
        self.history.append({"role": "user", "content": text})
        chunker = SentenceChunker()
        reply_parts: list[str] = []
        try:
            async for token in self.llm.stream_tokens(self.history):
                reply_parts.append(token)
                for sentence in chunker.feed(token):
                    await queue.put(sentence)
            remaining = chunker.flush()
            if remaining:
                await queue.put(remaining)
            self.history.append({"role": "assistant", "content": "".join(reply_parts)})
        finally:
            await queue.put(None)

