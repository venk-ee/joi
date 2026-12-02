"""Unit tests for PipelineOrchestrator using fake dependencies (no hardware/APIs)."""

import asyncio
from collections import deque

from joi.pipeline.orchestrator import PipelineOrchestrator


class FakeSource:
    """AudioSource fake returning queued (pcm_bytes, sample_rate) results."""

    def __init__(self, results: list[tuple[bytes, int]] | None = None):
        self.results = deque(results or [])
        self.calls = 0

    async def record(
        self,
        duration: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bytes, int]:
        self.calls += 1
        await asyncio.sleep(0)  # yield so the event loop stays responsive
        if self.results:
            return self.results.popleft()
        return b"", 16000


class FakeSink:
    """AudioSink fake capturing played audio."""

    def __init__(self):
        self.played: list[tuple[bytes, int]] = []
        self.stop_calls = 0

    async def play(
        self,
        audio: bytes | object,
        sample_rate: int = 24000,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        self.played.append((audio, sample_rate))  # type: ignore[arg-type]

    def stop(self) -> None:
        self.stop_calls += 1


class FakeSTT:
    """WhisperSTT fake returning canned transcripts."""

    def __init__(self, transcript: str = ""):
        self.transcript = transcript
        self.calls: list[tuple[bytes, int]] = []

    async def transcribe(self, audio_data: bytes, sample_rate: int) -> str:
        self.calls.append((audio_data, sample_rate))
        return self.transcript


class FakeLLM:
    """LLMClient fake streaming scripted tokens (one token list per request)."""

    def __init__(self, scripts: list[list[str]] | None = None):
        self.scripts = deque(scripts or [[]])
        self.requests: list[list[dict[str, str]]] = []

    async def stream_tokens(self, messages: list[dict], cancel_event=None):
        self.requests.append(messages)
        script = self.scripts.popleft() if len(self.scripts) > 1 else self.scripts[0]
        for token in script:
            yield token


class FakeTTS:
    """KokoroTTS fake returning deterministic audio per sentence."""

    SAMPLE_RATE = 24000

    async def synthesize(self, text: str, voice: str = "af_heart", speed: float = 1.0):
        return f"audio:{text}".encode(), self.SAMPLE_RATE


def make_orchestrator(
    *,
    source: FakeSource | None = None,
    stt: FakeSTT | None = None,
    llm: FakeLLM | None = None,
    sink: FakeSink | None = None,
    tts: FakeTTS | None = None,
) -> tuple[PipelineOrchestrator, FakeSource, FakeSTT, FakeLLM, FakeTTS, FakeSink]:
    source = source or FakeSource()
    stt = stt or FakeSTT()
    llm = llm or FakeLLM()
    tts = tts or FakeTTS()
    sink = sink or FakeSink()
    orch = PipelineOrchestrator(
        source=source, sink=sink, stt=stt, llm=llm, tts=tts  # type: ignore[arg-type]
    )
    return orch, source, stt, llm, tts, sink


async def test_run_turn_full_pipeline() -> None:
    pcm = b"\x01\x00" * 160
    source = FakeSource(results=[(pcm, 16000)])
    stt = FakeSTT(transcript="Hello world. How are you?")
    llm = FakeLLM(scripts=[["Hello ", "world. ", "How ", "are ", "you?"]])
    orch, _, _, _, _, sink = make_orchestrator(source=source, stt=stt, llm=llm)

    await orch.run_turn()

    # STT got the recorded audio and its sample rate
    assert stt.calls == [(pcm, 16000)]

    # LLM saw the user message in history
    assert llm.requests[0][0] == {"role": "user", "content": "Hello world. How are you?"}

    # Two sentences were synthesized and played, in order
    assert [p[1] for p in sink.played] == [24000, 24000]
    assert sink.played[0][0] == b"audio:Hello world."
    assert sink.played[1][0] == b"audio:How are you?"

    # History records both turns
    assert orch.history == [
        {"role": "user", "content": "Hello world. How are you?"},
        {"role": "assistant", "content": "Hello world. How are you?"},
    ]


async def test_run_turn_empty_audio_returns_early() -> None:
    stt = FakeSTT(transcript="should not be used")
    llm = FakeLLM(scripts=[["Hi."]])
    orch, source, stt_, llm_, _, sink = make_orchestrator(
        source=FakeSource(results=[(b"", 16000)]), stt=stt, llm=llm
    )

    await orch.run_turn()

    assert stt_.calls == []
    assert llm_.requests == []
    assert sink.played == []
    assert orch.history == []
    assert source.calls == 1


async def test_run_turn_empty_transcript_returns_early() -> None:
    source = FakeSource(results=[(b"\x00" * 32, 16000)])
    stt = FakeSTT(transcript="   ")
    llm = FakeLLM(scripts=[["Hi."]])
    orch, _, stt_, llm_, _, sink = make_orchestrator(source=source, stt=stt, llm=llm)

    await orch.run_turn()

    assert len(stt_.calls) == 1
    assert llm_.requests == []
    assert sink.played == []
    assert orch.history == []


async def test_stream_sentence_flushes_unterminated_reply() -> None:
    source = FakeSource(results=[(b"\x00" * 32, 16000)])
    stt = FakeSTT(transcript="question?")
    llm = FakeLLM(scripts=[["This reply has no ending punctuation"]])
    orch, _, _, _, _, sink = make_orchestrator(source=source, stt=stt, llm=llm)

    await orch.run_turn()

    assert len(sink.played) == 1
    assert sink.played[0][0] == b"audio:This reply has no ending punctuation"
    assert orch.history[-1] == {
        "role": "assistant",
        "content": "This reply has no ending punctuation",
    }


async def test_stream_sentence_abbreviation_not_split() -> None:
    source = FakeSource(results=[(b"\x00" * 32, 16000)])
    stt = FakeSTT(transcript="question?")
    llm = FakeLLM(scripts=[["Meet Dr. Smith. He is here."]])
    orch, _, _, _, _, sink = make_orchestrator(source=source, stt=stt, llm=llm)

    await orch.run_turn()

    played_texts = [p[0].decode() for p in sink.played]
    assert played_texts == ["audio:Meet Dr. Smith.", "audio:He is here."]


async def test_empty_tts_audio_is_not_played() -> None:
    class EmptyTTS(FakeTTS):
        async def synthesize(self, text: str, voice: str = "af_heart", speed: float = 1.0):
            return b"", self.SAMPLE_RATE

    source = FakeSource(results=[(b"\x00" * 32, 16000)])
    stt = FakeSTT(transcript="question?")
    llm = FakeLLM(scripts=[["Hi there."]])
    tts = EmptyTTS()
    orch, _, _, _, _, sink = make_orchestrator(source=source, stt=stt, llm=llm, tts=tts)

    await orch.run_turn()

    assert sink.played == []


async def test_history_accumulates_across_turns() -> None:
    source = FakeSource(
        results=[(b"\x00" * 32, 16000), (b"\x00" * 32, 16000)]
    )
    stt = FakeSTT(transcript="one")
    llm = FakeLLM(scripts=[["First answer."], ["Second answer."]])
    orch, _, _, _, _, sink = make_orchestrator(source=source, stt=stt, llm=llm)

    await orch.run_turn()
    await orch.run_turn()

    # Second LLM request includes the first turn's history
    second_request = orch.llm.requests[1]
    assert second_request[0] == {"role": "user", "content": "one"}
    assert second_request[1] == {"role": "assistant", "content": "First answer."}
    assert second_request[2] == {"role": "user", "content": "one"}
    assert len(orch.history) == 4


async def test_stop_sets_running_flag_and_stops_sink() -> None:
    orch, _, _, _, _, sink = make_orchestrator()
    orch._running = True

    await orch.stop()

    assert orch._running is False
    assert sink.stop_calls == 1


async def test_run_loops_until_stopped() -> None:
    source = FakeSource()  # always returns empty audio -> fast turns
    orch, source_, _, _, _, _ = make_orchestrator(source=source)

    task = asyncio.create_task(orch.run())
    for _ in range(100):
        await asyncio.sleep(0)
        if source_.calls >= 3:
            break

    assert source_.calls >= 3
    await orch.stop()
    await asyncio.wait_for(task, timeout=1)
    assert orch._running is False
