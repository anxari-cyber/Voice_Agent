"""Build the whole voice pipeline once: devices, models, orchestrator.

Used by both front-ends: the console (`voiceai run`) and the Nexa desktop app. Loading reports
progress through `progress(step, status, detail)`, so the app can show a loading screen.
"""

from __future__ import annotations

import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass

STEPS = (
    ("devices", "Audio devices"),
    ("stt", "Speech recognition"),
    ("tts", "Voice"),
    ("llm", "Language model"),
)


class EngineError(RuntimeError):
    pass


@dataclass
class Engine:
    settings: object
    orchestrator: object
    frontend: object
    audio: object
    mic: object
    player: object
    tts: object
    latency: object
    startup_s: float

    def close(self) -> None:
        self.orchestrator.close()
        self.audio.stop()
        self.latency.close()


def build_engine(
    ui=None,
    progress: Callable[[str, str, str], None] = lambda step, status, detail: None,
    log: Callable[[str], None] = print,
    on_ignored: Callable[[str, str], None] | None = None,
) -> Engine:
    """Load and warm up everything. `progress(step, "active"|"done"|"error", detail)`."""
    warnings.filterwarnings("ignore", category=UserWarning)  # harmless torch/Kokoro notes
    warnings.filterwarnings("ignore", category=FutureWarning)
    from agent.llm import LLMError, OllamaLLM
    from agent.memory import Memory
    from agent.prompt import PromptBuilder
    from config.settings import load_settings
    from metrics.latency import LatencyLog
    from pipeline.chunker import ClauseChunker
    from pipeline.orchestrator import AudioFrontEnd, Orchestrator
    from voice.audio_io import MicStream
    from voice.device_manager import AudioManager
    from voice.gpu_warm import GpuWarmer
    from voice.playback import Player
    from voice.stt import streaming_from_settings
    from voice.tts import kokoro_from_settings
    from voice.vad import SileroVAD

    settings = load_settings()
    started = time.perf_counter()

    from metrics.system_check import memory_warning, unload_other_models

    if settings.llm_unload_other_models:  # other models hold VRAM + memory the voice pipeline needs
        for name in unload_other_models(settings.llm_url, keep=settings.llm_model):
            log(f"Unloaded {name} from Ollama to free memory")
    warning = memory_warning()
    if warning:
        log(warning)

    # Devices are chosen automatically (the Windows default, probed before use) and watched for
    # hot-plug. With no mic yet, the agent still starts and picks one up when it's connected.
    progress("devices", "active", "")
    mic = MicStream()
    player = Player(sample_rate=24_000)
    audio = AudioManager(mic, player, mic_override=settings.mic_device,
                         speaker_override=settings.speaker_device, log=log)
    audio.start(monitor=False)
    progress("devices", "done", mic.device.label if mic.is_open else "waiting for a microphone")

    builder = PromptBuilder.from_file(settings.system_prompt_file, settings.llm_num_ctx, settings.llm_max_tokens)
    llm = OllamaLLM(settings.llm_url, settings.llm_model, settings.llm_num_ctx, settings.llm_max_tokens)
    llm_error: list[str] = []

    def warm_llm() -> None:  # may take ~30 s on a cold start from the HDD: do it in parallel
        try:
            llm.warm_up(builder.warm_up_messages())
        except LLMError as error:
            llm_error.append(str(error))

    progress("llm", "active", settings.llm_model)
    llm_thread = threading.Thread(target=warm_llm, daemon=True)
    llm_thread.start()
    progress("stt", "active", settings.stt_engine)
    stt = streaming_from_settings(settings)
    progress("stt", "done", settings.stt_engine)
    progress("tts", "active", "Kokoro")
    tts = kokoro_from_settings(settings)
    tts.warm_up()
    progress("tts", "done", "Kokoro")
    warmer = GpuWarmer()
    llm_thread.join()
    if llm_error:
        progress("llm", "error", llm_error[0])
        audio.stop()
        raise EngineError(f"The language model is not available: {llm_error[0]}\n"
                          "Is Ollama running? Start it from the Start menu, then try again.")
    progress("llm", "done", settings.llm_model)

    latency = LatencyLog(settings.latency_log)
    vad = SileroVAD(threshold=settings.vad_threshold, start_ms=settings.vad_start_ms,
                    end_ms=settings.vad_end_ms)
    from metrics.utterance_log import UtteranceLog

    utterances = UtteranceLog(settings.latency_log.parent / "utterances", enabled=settings.save_utterances)
    turn_detector = None
    if settings.smart_turn:
        from voice.turn_detector import SmartTurn

        turn_detector = SmartTurn(settings.models_dir / "smart_turn" / "smart-turn-v3.2-cpu.onnx",
                                  threshold=settings.smart_turn_threshold)
    frontend = AudioFrontEnd(audio, vad, stt, pre_roll_ms=settings.pre_roll_ms,
                             join_window_ms=settings.join_window_ms, latency=latency,
                             min_speech_ms=settings.min_speech_ms, on_ignored=on_ignored,
                             utterance_log=utterances, turn_detector=turn_detector,
                             max_wait_ms=settings.smart_turn_max_wait_ms,
                             entity_wait_ms=settings.entity_wait_ms, entity_max_ms=settings.entity_max_ms)
    audio.on_mic_change = frontend.reset_audio
    orchestrator = Orchestrator(frontend, llm, builder, Memory(), tts, player, latency=latency,
                                warmer=warmer, chunker_factory=ClauseChunker, ui=ui,
                                speculate=settings.speculate)
    audio.start_monitor()
    return Engine(settings, orchestrator, frontend, audio, mic, player, tts, latency,
                  time.perf_counter() - started)
