"""Unit tests for audio protocols and hardware audio wrappers (mocked, no real devices)."""

import asyncio
from unittest.mock import MagicMock

import numpy as np
import pytest

from joi.audio import AudioSink, AudioSource, HardwareMicrophone, HardwareSpeaker


class MockAudioSource:
    """In-memory AudioSource returning canned PCM data."""

    def __init__(self, pcm: bytes = b"", sample_rate: int = 16000):
        self._pcm = pcm
        self._sample_rate = sample_rate
        self.record_calls: list[tuple[float | None, asyncio.Event | None]] = []

    async def record(
        self,
        duration: float | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bytes, int]:
        self.record_calls.append((duration, cancel_event))
        return self._pcm, self._sample_rate


class MockAudioSink:
    """In-memory AudioSink capturing everything played to it."""

    def __init__(self):
        self.played: list[tuple[np.ndarray, int]] = []
        self.stop_calls = 0

    async def play(
        self,
        audio: bytes | np.ndarray,
        sample_rate: int = 24000,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        if isinstance(audio, bytes):
            audio = np.frombuffer(audio, dtype=np.int16)
        self.played.append((np.asarray(audio), sample_rate))

    def stop(self) -> None:
        self.stop_calls += 1


def test_hardware_microphone_conforms_to_audio_source() -> None:
    assert isinstance(HardwareMicrophone(), AudioSource)


def test_hardware_speaker_conforms_to_audio_sink() -> None:
    assert isinstance(HardwareSpeaker(), AudioSink)


def test_mock_source_and_sink_conform_to_protocols() -> None:
    assert isinstance(MockAudioSource(), AudioSource)
    assert isinstance(MockAudioSink(), AudioSink)


async def test_mock_source_sink_roundtrip() -> None:
    pcm = np.arange(100, dtype=np.int16).tobytes()
    source = MockAudioSource(pcm=pcm, sample_rate=16000)
    sink = MockAudioSink()

    audio, sample_rate = await source.record(duration=0.5)
    await sink.play(audio, sample_rate=sample_rate)

    assert source.record_calls == [(0.5, None)]
    assert len(sink.played) == 1
    played_audio, played_rate = sink.played[0]
    assert played_rate == 16000
    assert played_audio.dtype == np.int16
    assert played_audio.tobytes() == pcm


@pytest.fixture
def mock_sd(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the sounddevice module inside joi.audio.speaker with a mock."""
    sd = MagicMock()
    sd.get_stream.return_value.active = False  # exit the playback wait loop immediately
    monkeypatch.setattr("joi.audio.speaker.sd", sd)
    return sd


async def test_speaker_plays_bytes_as_int16(mock_sd: MagicMock) -> None:
    speaker = HardwareSpeaker(sample_rate=24000)
    pcm = np.array([0, 1000, -1000, 0], dtype=np.int16).tobytes()

    await speaker.play(pcm, sample_rate=16000)

    mock_sd.play.assert_called_once()
    played_array, = mock_sd.play.call_args.args
    assert played_array.dtype == np.int16
    assert played_array.tolist() == [0, 1000, -1000, 0]
    assert mock_sd.play.call_args.kwargs["samplerate"] == 16000


async def test_speaker_defaults_to_instance_sample_rate(mock_sd: MagicMock) -> None:
    speaker = HardwareSpeaker(sample_rate=8000)

    await speaker.play(np.zeros(10, dtype=np.int16))

    assert mock_sd.play.call_args.kwargs["samplerate"] == 8000


async def test_speaker_ignores_empty_audio(mock_sd: MagicMock) -> None:
    speaker = HardwareSpeaker()

    await speaker.play(b"")
    await speaker.play(np.array([], dtype=np.int16))

    mock_sd.play.assert_not_called()


async def test_speaker_reshapes_mono_to_stereo(mock_sd: MagicMock) -> None:
    speaker = HardwareSpeaker(channels=2)

    await speaker.play(np.arange(4, dtype=np.int16))

    played_array, = mock_sd.play.call_args.args
    assert played_array.shape == (2, 2)


async def test_speaker_skips_reshape_when_not_divisible(mock_sd: MagicMock) -> None:
    speaker = HardwareSpeaker(channels=2)

    await speaker.play(np.arange(5, dtype=np.int16))

    played_array, = mock_sd.play.call_args.args
    assert played_array.ndim == 1
    assert played_array.shape == (5,)


async def test_speaker_cancel_event_stops_playback(mock_sd: MagicMock) -> None:
    mock_sd.get_stream.return_value.active = True
    speaker = HardwareSpeaker()
    cancel_event = asyncio.Event()
    cancel_event.set()

    await speaker.play(np.zeros(10, dtype=np.int16), cancel_event=cancel_event)

    mock_sd.stop.assert_called_once()


def test_speaker_stop_calls_sd_stop(mock_sd: MagicMock) -> None:
    HardwareSpeaker().stop()
    mock_sd.stop.assert_called_once()
