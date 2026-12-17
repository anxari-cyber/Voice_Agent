from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The VoiceAI-Agent folder. Relative paths in settings are resolved against it, so the agent
# works no matter which folder it is started from.
PROJECT_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """All settings come from environment variables or .env, prefixed with VOICEAI_."""

    project_root: Path | None = None
    # Where downloaded models live (Parakeet, Kokoro, Smart Turn). Can point to another drive.
    models_dir: Path = Path("models")

    # Audio devices: name substring or index; empty means the system default device.
    mic_device: str | None = None
    speaker_device: str | None = None
    # Bluetooth, recognised by the Windows driver that created the endpoint (not by its name)
    bluetooth_enumerators: list[str] = ["BTHENUM", "BTHHFENUM", "BTHLEDEVICE", "BTHLE"]
    bluetooth_handsfree_enumerators: list[str] = ["BTHHFENUM"]  # hands-free (call) mics/speakers
    # With Bluetooth earbuds as speaker, use a non-Bluetooth mic if one works: the earbuds stay
    # in high-quality stereo mode, there is no echo, and you can interrupt (full duplex).
    prefer_non_bluetooth_mic: bool = True
    # Phone as the microphone (Bluetooth earbuds' mics are phone-call quality: measured
    # 2026-12-15, every recogniser misheard them). The AndroidMic PC app plays the phone's mic
    # into VB-CABLE; Nexa listens to the cable's recording side ONLY (never falls back to the
    # earbuds' mic, which would switch them to call mode) and starts the PC app if needed.
    phone_mic: bool = False
    phone_mic_device: str = "CABLE Output"  # the virtual cable's recording side
    phone_mic_app: Path = Path(r"C:\Program Files\AndroidMic\android-mic.exe")
    # With the phone mic, while Nexa runs: earbuds that connect become the speaker, and when they
    # disconnect (or Windows picks the virtual cable) wired headphones / speakers take over.
    follow_earbuds: bool = True
    # With the phone mic: a plugged-in wired / USB headset mic is used instead of the phone (and
    # its headphones as the speaker) for as long as it is plugged in.
    headset_mic_first: bool = True
    # Desktop app: before the first answer, check the phone mic is streaming (phone_mic), the
    # earbuds are the speaker, and you can be heard ("Say something").
    startup_check: bool = True
    # "The headset mutes its mic while Nexa speaks" (measured: AirPods, 2026-10-03, ~-90 dBFS):
    # raw mic below this level during playback, after this much of Nexa's voice
    half_duplex_db: float = -75.0
    half_duplex_after_s: float = 3.0
    # Narrowband check (voice/bandwidth.py): share of the speech energy above the cutoff.
    # Measured 2026-10-05: AirPods hands-free 0.000% above 4 kHz; wideband mics have a few %.
    bandwidth_cutoff_hz: float = 4000.0
    bandwidth_narrowband_share: float = 0.001  # below this share = phone-call (8 kHz) audio
    bandwidth_min_level_db: float = -45.0  # frames quieter than this are not speech
    bandwidth_measure_s: float = 2.0  # seconds of loud audio before deciding (live)

    # LLM (Voice Brain), served locally by Ollama.
    llm_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:4b-instruct-2507-q4_K_M"
    llm_num_ctx: int = 4096
    llm_max_tokens: int = 200
    system_prompt_file: Path = Path("config/system_prompt.md")
    llm_unload_other_models: bool = True  # free VRAM/memory held by other Ollama models at startup

    # Speech-to-text. Pick the model by measuring on your voice: python -m bench.stt_bakeoff
    stt_engine: str = "parakeet"  # parakeet (any onnx-asr model) | whisper (faster-whisper)
    stt_onnx_model: str = "nemo-parakeet-tdt-0.6b-v2"  # onnx-asr model name
    stt_onnx_dir: str = "parakeet-tdt-0.6b-v2"  # folder under models_dir (downloaded if missing)
    stt_quantization: str = "int8"  # "" = full precision
    stt_candidates_file: Path = Path("config/stt_candidates.json")  # models the bake-off compares
    stt_max_decode_ms: float = 300.0  # bake-off: a model is only chosen if its p95 decode is faster
    # bake-off --apply needs this many wideband takes: phone-call (8 kHz) audio can't choose a model
    # (2026-10-05: on 13 AirPods takes every model failed, 76-100% WER)
    stt_bakeoff_min_wideband: int = 10
    stt_model: str = "small.en"  # used by the whisper engine
    stt_device: str = "auto"
    stt_compute_type: str = "auto"
    stt_partial_threads: int = 3  # CPU threads for partial decodes; the final uses all cores
    stt_trim_after_s: float = 2.5  # decode window length before confirmed words move out

    # Text-to-speech.
    tts_engine: str = "kokoro"
    tts_voice: str = "af_heart"
    tts_device: str = "cuda"
    tts_speed: float = 1.0
    tts_torch_threads: int = 2  # keep CPU cores free for Parakeet, the VAD and audio threads

    # Voice activity detection and turn taking.
    vad_threshold: float = 0.5
    vad_start_ms: int = 64
    vad_end_ms: int = 200
    pre_roll_ms: int = 500
    join_window_ms: int = 500  # silence before answering a complete sentence (sweep 2026-09-30)
    min_speech_ms: int = 350  # shorter turns (clicks, breaths, noise) are ignored
    save_utterances: bool = False  # diagnostics: keep the last 20 things you said (logs/utterances)
    bargein_min_ms: int = 160
    # Barge-in (plan 1b step 4): the mic stays live while Nexa talks. Needs echo cancellation.
    bargein: bool = True
    aec: bool = True  # WebRTC echo cancellation on the local mic (voice/aec.py)
    aec_noise_suppression: bool = True
    aec_warmup_s: float = 2.0  # seconds of Nexa's voice before barge-in pauses instantly
    backchannel_max_ms: int = 500  # "yeah" / "okay" shorter than this doesn't stop Nexa
    # Voice ID first: with a voice profile, Nexa keeps talking while it checks whose voice it
    # hears, and pauses only for yours (other people never stop it). See pipeline/orchestrator.py.
    bargein_voice_first: bool = True
    bargein_voice_first_ms: int = 450  # first check this long after speech starts
    bargein_voice_recheck_ms: int = 800  # unsure: once more here, then "not you" keeps talking
    bargein_voice_other_max: float = 0.25  # a score below this is surely someone else
    smart_turn: bool = True  # semantic end-of-turn detection (voice/turn_detector.py)
    smart_turn_threshold: float = 0.8  # best of 0.5-0.9 (2026-10-01): 0 normal sentences slowed
    smart_turn_max_wait_ms: int = 1600  # sentence judged unfinished: answer anyway after this silence
    entity_wait_ms: int = 1200  # numbers / emails / addresses: silence needed to end the turn
    entity_max_ms: int = 1800  # ... when the pause comes right after a digit group or letter
    speculate: bool = True  # prepare the answer during the wait, play it only on commit

    # Custom vocabulary (names, places, terms): a file you can edit (also in Settings). Built
    # from the knowledge pages, your documents folder and names you spell to Nexa.
    vocabulary_file: Path = Path("config/vocabulary.json")
    vocabulary_sources: list[Path] = [Path("knowledge")]
    documents_dir: Path | None = None  # your own documents (.md / .txt), optional
    vocabulary_min_count: int = 2  # a capitalised phrase must appear this often in the sources
    vocabulary_max_terms: int = 300
    vocabulary_match: float = 0.8  # similarity needed to correct an unsure word to a known term
    vocabulary_unsure_logprob: float = -0.5  # only words the recogniser was this unsure about
    vocabulary_in_prompt: int = 40  # terms listed for the language model (0 = none)

    # "Please repeat" (plan A5): when several words of a turn are unsure, the language model is
    # told which ones and asks you to repeat (in its own words). Calibrate: bench.stt_bakeoff.
    repeat_word_logprob: float = -1.0  # a word below this log-probability is unsure
    repeat_min_words: int = 2  # this many unsure words ...
    repeat_min_fraction: float = 0.3  # ... and at least this share of the turn
    repeat_max_in_row: int = 1  # never ask more often than this in a row

    # Voice ID ("only my voice", voice/speaker_id.py): with a voice profile, turns spoken by
    # someone else are ignored and don't interrupt Nexa. Enrol in the app (startup / Settings).
    voice_id: bool = True
    voice_id_model: Path = Path("models/speaker/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx")
    voice_id_profile: Path = Path("config/voice_profile.json")  # your voice (git-ignored)
    voice_id_threshold: float = 0.45  # cosine similarity needed (live 2026-12-17, enrolled on the phone mic:
    # you 0.56-0.95, a friend next to you <= 0.39; at 0.25 the friend got answers)
    voice_id_short_s: float = 1.0  # turns with less speech than this ("Stop.") ...
    voice_id_short_threshold: float = 0.40  # ... need this much (live 2026-12-17: you >= 0.56, others <= 0.25)
    # A word shorter than min_speech_ms ("Hello?") is answered when Voice ID scores it this high
    # (live 2026-12-17: your short words 0.49-0.52, a friend's 0.28-0.37). Needs a profile.
    short_word_min_ms: int = 150
    short_word_voice_threshold: float = 0.45
    # Your voice (this many seconds) but no English words, e.g. Urdu: Nexa says this instead of
    # staying silent, at most once every not_english_every_s. Empty = stay silent.
    not_english_reply: str = "Sorry, I only understand English."
    not_english_min_s: float = 1.5
    not_english_every_s: float = 30.0

    # Listen test: only show (and save) what speech recognition heard, no answers.
    listen_dir: Path = Path("logs/listen")

    latency_log: Path = Path("logs/latency.jsonl")

    model_config = SettingsConfigDict(env_file=PROJECT_DIR / ".env", env_prefix="VOICEAI_", extra="ignore")

    @field_validator("models_dir", "system_prompt_file", "latency_log", "vocabulary_file", "listen_dir",
                     "stt_candidates_file", "voice_id_model", "voice_id_profile")
    @classmethod
    def _relative_to_project(cls, value: Path) -> Path:
        value = Path(value)
        return value if value.is_absolute() else PROJECT_DIR / value

    @field_validator("documents_dir", mode="before")
    @classmethod
    def _optional_folder(cls, value):
        if value is None or not str(value).strip():
            return None  # empty = no documents folder (not "the current folder")
        value = Path(str(value).strip())
        return value if value.is_absolute() else PROJECT_DIR / value

    @field_validator("vocabulary_sources")
    @classmethod
    def _sources_relative(cls, value: list[Path]) -> list[Path]:
        return [Path(v) if Path(v).is_absolute() else PROJECT_DIR / v for v in value]


def load_settings() -> Settings:
    return Settings()
