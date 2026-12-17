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
from pathlib import Path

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
    voice_id: object = None  # voice.speaker_id.VoiceID (None: off or the model is missing)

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
    mic_override, phone_watchdog, speaker_watchdog = settings.mic_device, None, None
    if settings.phone_mic:  # phone as mic: only the virtual cable, never the earbuds' mic
        mic_override = settings.phone_mic_device
        from app.startup_check import PhoneMicApp, PhoneMicWatchdog

        phone_app = PhoneMicApp(settings.phone_mic_app)
        try:  # the PC app listens for the phone while the models load
            if phone_app.ensure() == "missing":
                log(f"[audio] The AndroidMic PC app was not found: {settings.phone_mic_app}")
        except OSError as error:
            log(f"[audio] Could not start the AndroidMic PC app: {error}")
        phone_watchdog = PhoneMicWatchdog(phone_app, log)
        if settings.follow_earbuds:
            from app.startup_check import SpeakerWatchdog

            speaker_watchdog = SpeakerWatchdog(log, settings.bluetooth_enumerators,
                                               settings.bluetooth_handsfree_enumerators)
    mic = MicStream()
    player = Player(sample_rate=24_000)
    audio = AudioManager(mic, player, mic_override=mic_override,
                         bluetooth=settings.bluetooth_enumerators, handsfree=settings.bluetooth_handsfree_enumerators,
                         prefer_non_bluetooth_mic=settings.prefer_non_bluetooth_mic,
                         speaker_override=settings.speaker_device, log=log,
                         mic_only_override=settings.phone_mic,
                         wired_mic_first=settings.phone_mic and settings.headset_mic_first)
    audio.start(monitor=False)
    progress("devices", "done", mic.device.label if mic.is_open else "waiting for a microphone")
    source, canceller = audio, None
    if settings.aec:  # echo cancellation in the local audio layer (voice/aec.py)
        try:
            from voice.aec import EchoCancelledSource, EchoCanceller

            hint = player.output_latency_ms + (mic._stream.latency * 1000 if mic._stream is not None else 0.0)
            canceller = EchoCanceller(
                delay_hint_ms=hint or 60.0, noise_suppression=settings.aec_noise_suppression,
                warmup_s=settings.aec_warmup_s, half_duplex_db=settings.half_duplex_db,
                half_duplex_after_s=settings.half_duplex_after_s,
                on_half_duplex=lambda: log("[audio] This microphone goes silent while Nexa speaks (the headset "
                                           "mutes it during playback), so you can't interrupt by voice. Use the "
                                           "Stop button, or a non-Bluetooth microphone."))
            player.on_played = canceller.feed_reverse
            source = EchoCancelledSource(audio, canceller)
        except Exception as error:  # noqa: BLE001 - no AEC means no barge-in, not no agent
            log(f"Echo cancellation is not available ({error}); barge-in is off")
    bargein = settings.bargein and canceller is not None

    builder = PromptBuilder.from_file(settings.system_prompt_file, settings.llm_num_ctx, settings.llm_max_tokens)
    from pipeline.vocabulary import from_settings as vocabulary_from_settings

    vocabulary = vocabulary_from_settings(settings)  # rebuilt when a knowledge page / document changed
    builder.set_extra(vocabulary.prompt_hint(settings.vocabulary_in_prompt))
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
    listen_log = UtteranceLog(Path(settings.listen_dir) / time.strftime("%Y%m%d-%H%M%S"), keep=10**9, enabled=False)
    voice_id = None
    if settings.voice_id:  # "only my voice": other people's speech is ignored once you enrolled
        if settings.voice_id_model.is_file():
            from voice.speaker_id import SpeakerEmbedder, VoiceID

            voice_id = VoiceID(SpeakerEmbedder(settings.voice_id_model), settings.voice_id_profile,
                               settings.voice_id_threshold, settings.voice_id_short_s,
                               settings.voice_id_short_threshold)
        else:
            log(f"Voice ID is off: model missing ({settings.voice_id_model}). Run: python -m bench.download_models")
    turn_detector = None
    if settings.smart_turn:
        from voice.turn_detector import SmartTurn

        turn_detector = SmartTurn(settings.models_dir / "smart_turn" / "smart-turn-v3.2-cpu.onnx",
                                  threshold=settings.smart_turn_threshold)
    frontend = AudioFrontEnd(source, vad, stt, pre_roll_ms=settings.pre_roll_ms,
                             join_window_ms=settings.join_window_ms, latency=latency,
                             min_speech_ms=settings.min_speech_ms, on_ignored=on_ignored,
                             utterance_log=utterances, turn_detector=turn_detector,
                             max_wait_ms=settings.smart_turn_max_wait_ms,
                             entity_wait_ms=settings.entity_wait_ms, entity_max_ms=settings.entity_max_ms,
                             bargein=bargein, vocabulary=vocabulary, listen_log=listen_log,
                             unsure_rule=(settings.repeat_word_logprob, settings.repeat_min_words,
                                          settings.repeat_min_fraction), voice_id=voice_id)
    frontend.short_word_min_s = settings.short_word_min_ms / 1000
    frontend.short_word_threshold = settings.short_word_voice_threshold
    frontend.not_english_reply = settings.not_english_reply
    frontend.not_english_min_s = settings.not_english_min_s
    frontend.not_english_every_s = settings.not_english_every_s

    from voice.bandwidth import NARROWBAND_WARNING, BandwidthMonitor

    def bandwidth_result(result) -> None:
        if result.narrowband:
            log(f"[audio] {NARROWBAND_WARNING}")

    audio.bandwidth = BandwidthMonitor(settings, on_result=bandwidth_result)

    def on_mic_change() -> None:
        frontend.reset_audio()
        audio.bandwidth.reset()  # a new mic: measure its bandwidth again
        if canceller is not None:
            canceller.reset()  # a new echo path: measure the delay and converge again

    audio.on_mic_change = on_mic_change
    orchestrator = Orchestrator(frontend, llm, builder, Memory(), tts, player, latency=latency,
                                warmer=warmer, chunker_factory=ClauseChunker, ui=ui,
                                speculate=settings.speculate, bargein=bargein, canceller=canceller,
                                backchannel_max_ms=settings.backchannel_max_ms, vad_end_ms=settings.vad_end_ms,
                                repeat_max_in_row=settings.repeat_max_in_row,
                                voice_first=settings.bargein_voice_first,
                                voice_first_ms=settings.bargein_voice_first_ms,
                                voice_recheck_ms=settings.bargein_voice_recheck_ms,
                                voice_other_max=settings.bargein_voice_other_max)
    orchestrator.vocabulary, orchestrator.builder_hint = vocabulary, settings.vocabulary_in_prompt
    audio.start_monitor()
    if phone_watchdog is not None:  # the phone dropped off while talking: be ready for it again
        phone_watchdog.start()
    if speaker_watchdog is not None:  # earbuds in/out while talking: switch the speaker, no restart
        speaker_watchdog.start()
    return Engine(settings, orchestrator, frontend, audio, mic, player, tts, latency,
                  time.perf_counter() - started, voice_id)
