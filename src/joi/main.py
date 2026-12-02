"""Entrypoint for the Joi voice assistant pipeline."""

import asyncio
import logging

from dotenv import load_dotenv

from joi.audio import DummyMicrophone, HardwareSpeaker
from joi.llm.client import LLMClient
from joi.pipeline.orchestrator import PipelineOrchestrator
from joi.speech.stt import WhisperSTT
from joi.speech.tts import KokoroTTS


def build_orchestrator() -> PipelineOrchestrator:
    tts = KokoroTTS()
    return PipelineOrchestrator(
        source=DummyMicrophone(tts),
        sink=HardwareSpeaker(),
        stt=WhisperSTT(),
        llm=LLMClient(),
        tts=tts,
    )


async def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    orchestrator = build_orchestrator()
    try:
        await orchestrator.run()
    finally:
        await orchestrator.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye!")
