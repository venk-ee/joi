"""Unit tests for KokoroTTS empty-input guard and long-text chunking."""

from unittest.mock import MagicMock

import numpy as np

from joi.parser.chunker import split_long_text
from joi.speech.tts import KOKORO_SAMPLE_RATE, KokoroTTS


def _make_mock_tts(side_effect=None) -> KokoroTTS:
    tts = KokoroTTS.__new__(KokoroTTS)
    tts.model = MagicMock()
    if side_effect is not None:
        tts.model.create.side_effect = side_effect
    else:
        tts.model.create.return_value = (np.array([0.5, -0.5], dtype=np.float32), KOKORO_SAMPLE_RATE)
    return tts


async def test_tts_skips_empty_and_punctuation_only_text() -> None:
    tts = _make_mock_tts()
    for text in ("", "   ", "...", "---"):
        audio, sr = await tts.synthesize(text)
        assert audio == b""
        assert sr == KOKORO_SAMPLE_RATE
    tts.model.create.assert_not_called()


async def test_tts_synthesizes_normal_text() -> None:
    tts = _make_mock_tts()
    audio, sr = await tts.synthesize("Hello world.")
    assert sr == KOKORO_SAMPLE_RATE
    pcm = np.frombuffer(audio, dtype=np.int16)
    assert len(pcm) == 2
    tts.model.create.assert_called_once_with("Hello world.", "af_heart", 1.0)


async def test_tts_splits_long_text_and_concatenates_audio() -> None:
    tts = _make_mock_tts()
    long_text = ", ".join(["this is a fairly long clause"] * 20)
    chunks = split_long_text(long_text)
    assert len(chunks) > 1
    assert all(len(c) <= 350 for c in chunks)

    audio, sr = await tts.synthesize(long_text)
    assert sr == KOKORO_SAMPLE_RATE
    assert tts.model.create.call_count == len(chunks)
    pcm = np.frombuffer(audio, dtype=np.int16)
    assert len(pcm) == 2 * len(chunks)
