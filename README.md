# Nexa: a private voice assistant that runs on your own PC

Nexa is a voice assistant for Windows that you talk to like a person. You speak, it answers out
loud in about 0.7 seconds, and you can interrupt it at any time. Every model runs on your own
computer: **no cloud, no API keys, no account**, and nothing you say leaves the PC.

This repository holds the whole MVP: the voice pipeline, the desktop app, the tests and the
benchmarks used to tune it.

- [What Nexa can do](#what-nexa-can-do)
- [How it works](#how-it-works)
- [The stack: models and libraries](#the-stack-models-and-libraries)
- [Measured performance](#measured-performance)
- [Privacy: what stays on your PC](#privacy-what-stays-on-your-pc)
- [Project structure](#project-structure)
- [Run Nexa on your PC](#run-nexa-on-your-pc)
- [Development, tests and benchmarks](#development-tests-and-benchmarks)
- [Limits of this MVP](#limits-of-this-mvp)

---

## What Nexa can do

- **Spoken conversation.** Talk naturally. Nexa shows live captions while you speak and answers
  with a natural voice, starting to speak before the whole answer is written.
- **Knows when you have finished.** It doesn't just wait for silence: a turn-detection model
  listens to *how* you spoke, so a pause in the middle of a sentence doesn't cut you off. It is
  more patient while you dictate a phone number, an email address or a spelling.
- **Interrupt it any time.** Start talking while Nexa speaks: it pauses within about 0.1 s,
  listens, and decides. "Okay" or "yeah" lets it continue; a real question stops it, and it only
  remembers the part of its answer you actually heard.
- **Only your voice (Voice ID).** Record your voice once (30 seconds). After that, people talking
  behind you are ignored, and if they talk during an answer, Nexa continues the answer.
- **Echo cancellation.** Nexa doesn't hear itself through your speakers.
- **Picks your devices automatically**, and follows you when you plug in or connect a headset.
- **Your phone as the microphone** (optional). Bluetooth earbud mics are muffled; an Android
  phone's mic over Wi-Fi is much clearer. A startup check makes sure the phone, the earbuds and
  your voice all work before the first answer.
- **Custom vocabulary.** Names and terms it should recognise (Settings → *Words Nexa should
  know*). It is filled automatically from the pages in `knowledge/` and names you spell to it.
- **Desktop app** with an animated orb, captions, conversation history, mute / stop / new chat,
  voice and speed settings, and dark / light themes.

---

## How it works

```
                        ┌──────────────── your PC ─────────────────┐
 Microphone ──► Echo canceller ──► Silero VAD ──► Parakeet STT (live words)
 (or phone)     (WebRTC AEC3)      "is someone       │
                                    speaking?"       ▼
                                             Smart Turn + text rules: "finished?"
                                                     │        Voice ID: "is it you?"
                                                     ▼
                                         Qwen3-4B via Ollama (streams words)
                                                     │
                                                     ▼
                                       Clause chunker ──► Kokoro TTS ──► Speaker
                                                                         (earbuds)
                        └──────────────────────────────────────────┘
```

One turn, step by step:

1. **Listen.** The microphone is read in 20 ms blocks. The WebRTC echo canceller removes Nexa's
   own voice, using exactly what was sent to the speaker as the reference.
2. **Detect speech.** Silero VAD decides, every 32 ms, whether someone is speaking.
3. **Transcribe while you talk.** Parakeet turns speech into text continuously, so the live
   caption updates as you speak and the final transcript is ready about 0.1 s after you stop.
4. **Decide that you finished.** When you pause, Smart Turn (a small audio model) and text rules
   (an unfinished sentence, a number being dictated) decide whether the turn is over. A complete
   sentence is answered after 0.5 s of silence; an unfinished one waits longer.
5. **Check the speaker.** Voice ID compares the sentence with your recorded voice (about 40 ms,
   done during that pause). Someone else's sentence is ignored.
6. **Think, starting early.** Nexa starts the language model *speculatively* during the pause.
   If you continue talking, that answer is thrown away; if not, it's already on its way.
7. **Speak clause by clause.** The answer streams from Qwen3-4B. Each clause is turned into
   speakable text (numbers, symbols, abbreviations), sent to Kokoro, and played while the next
   one is generated.
8. **Barge-in.** While Nexa speaks, the mic stays open. If you talk, Nexa pauses, listens, and
   then either continues (a backchannel like "okay", its own echo, or another person) or stops
   and answers your new question.
9. **Remember.** The conversation history keeps what you said and only the part of each answer
   you heard, within the model's context budget.

The desktop window is a local web page (HTML/CSS/JS) shown in a native window by pywebview. It
talks to the engine over a WebSocket on `127.0.0.1` with a random port and a fresh token every
launch ([ui/PROTOCOL.md](VoiceAI-Agent/ui/PROTOCOL.md)).

---

## The stack: models and libraries

### Models (all run locally)

| Job | Model | Size | Runs on | License |
|---|---|---|---|---|
| Is someone speaking? | [Silero VAD v6](https://github.com/snakers4/silero-vad) (ONNX, bundled in the repo) | 1 MB | CPU | MIT |
| Speech to text | [NVIDIA Parakeet TDT 0.6B v2](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx), int8 ONNX | 630 MB | CPU | CC-BY-4.0 |
| Has the user finished? | [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) (ONNX) | 8 MB | CPU | BSD-2-Clause |
| Whose voice is it? | [3D-Speaker CAM++](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced) (ONNX from [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)) | 28 MB | CPU | Apache-2.0 |
| The brain (LLM) | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), Q4_K_M, via [Ollama](https://ollama.com) | 2.5 GB | GPU | Apache-2.0 |
| Text to speech | [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (PyTorch) | 313 MB | GPU | Apache-2.0 |
| Backup STT (optional) | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) small.en | 480 MB | GPU | MIT |

Why these: each one was chosen by measuring it on this PC and on the user's own voice. The
reports are in [implementation.md](implementation.md) and the `bench/` folder.

### Libraries

| Library | Version tested | What Nexa uses it for |
|---|---|---|
| Python | 3.10.11 | Everything (3.10–3.12 supported) |
| [onnx-asr](https://github.com/istupakov/onnx-asr) | 0.12.0 | Runs Parakeet, Silero VAD and the speaker-model features |
| [onnxruntime-directml](https://onnxruntime.ai) | 1.23.0 | ONNX inference (DirectML works on any Windows GPU, including RTX 50-series) |
| [PyTorch](https://pytorch.org) (CUDA 12.8) | 2.11.0 | Runs Kokoro on the GPU |
| [kokoro](https://github.com/hexgrad/kokoro) + misaki + spaCy | 0.9.4 / 0.9.4 / 3.8 | Text-to-speech and English pronunciation |
| [transformers](https://github.com/huggingface/transformers) | 5.17 | Whisper audio features for Smart Turn |
| [livekit](https://github.com/livekit/python-sdks) (WebRTC APM) | 1.1.20 | Echo cancellation and noise suppression |
| [sounddevice](https://python-sounddevice.readthedocs.io) | 0.5.6 | Microphone and speaker streams (PortAudio) |
| [pycaw](https://github.com/AndreMiras/pycaw) | 20260927 | Windows default devices, switching the default speaker |
| [httpx](https://www.python-httpx.org) | 0.28 | Streaming connection to Ollama |
| [pywebview](https://pywebview.flowrl.com) | 6.2 | The desktop window (Edge WebView2) |
| [websockets](https://websockets.readthedocs.io) | 16.1 | Live link between engine and window |
| [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) | 2.15 | Settings from `.env` |
| [psutil](https://github.com/giampaolo/psutil) | 7.2 | Finds and restarts the AndroidMic PC app |
| numpy, num2words | 2.2 / 0.5 | Audio maths; numbers to words for the voice and for WER |
| pytest, ruff | 9.1 / 0.16 | Tests and linting |

### Outside programs

| Program | Needed? | What for |
|---|---|---|
| [Ollama](https://ollama.com/download) 0.40 | **Yes** | Serves the LLM on `127.0.0.1:11434` |
| [VB-CABLE](https://vb-audio.com/Cable/) | Only for the phone mic | A virtual microphone the phone's audio arrives on |
| [AndroidMic](https://github.com/teamclouday/AndroidMic) 2.2 (GPL-3.0) | Only for the phone mic | Streams the phone's mic to the PC over Wi-Fi |

Licenses of the bundled file and downloaded models: [THIRD_PARTY_NOTICES.md](VoiceAI-Agent/THIRD_PARTY_NOTICES.md).

---

## Measured performance

On an RTX 5050 8 GB, Ryzen 5 7500F, 32 GB RAM, Windows 11 (details: [implementation.md](implementation.md)):

| What | Result |
|---|---|
| You stop talking → first sound of the answer | **≈ 0.65–0.7 s** (p50), p95 ≈ 0.72 s |
| Speech-to-text final transcript | 65–130 ms per sentence |
| LLM speed | ≈ 120 tokens/s |
| Kokoro, one clause | 56–72 ms |
| You start talking → Nexa silent (barge-in) | 94 ms p50 wired; ≈ 250 ms with Bluetooth earbuds (their own buffer) |
| Voice ID check | ≈ 40 ms on the CPU, hidden in the pause after you speak |

---

## Privacy: what stays on your PC

- All audio, transcripts and answers are processed locally. Ollama listens only on `127.0.0.1`.
- The internet is used **only during setup**: installing packages and downloading the models.
  After that Nexa works offline. (The phone mic needs your Wi-Fi network, not the internet.)
- Personal files are kept out of git (`.gitignore`): your `.env`, your voice profile
  (`config/voice_profile.json`), your vocabulary and UI settings, recordings and logs.
- Saving what you said (for accuracy checks) is **off** unless you turn it on in Settings.

---

## Project structure

```
Voice_agent/
├── Nexa.cmd, talk.cmd, listen.cmd    launchers (desktop app, console, listen test)
├── plan_v3_roadmap.md, implementation.md, ...   the plan and the measured results
└── VoiceAI-Agent/                    the Python project
    ├── app/        desktop app, engine builder, startup checks, console entry point
    ├── pipeline/   the conversation loop: turns, barge-in, chunking, text normalising, vocabulary
    ├── voice/      mic, speaker, devices, echo canceller, VAD, STT, TTS, Smart Turn, Voice ID
    ├── agent/      LLM client (Ollama), prompt builder, conversation memory
    ├── ui/         the window: web page (ui/web), local server, event hub
    ├── config/     settings.py (all settings), the system prompt
    ├── knowledge/  public web pages used for the vocabulary
    ├── metrics/    latency log, word error rate, health checks
    ├── bench/      benchmarks and model downloads
    ├── tests/      331 tests (no microphone needed)
    └── models/     downloaded models (not in git)
```

---

## Run Nexa on your PC

### What you need

- **Windows 10 or 11.**
- **Python 3.10, 3.11 or 3.12** ([python.org](https://www.python.org/downloads/windows/)).
- **An NVIDIA GPU** with about 6 GB of VRAM or more is recommended (Kokoro and Qwen run on it;
  tested on 8 GB). Without one, Ollama and Kokoro fall back to the CPU and answers are much slower.
- **About 8 GB of free disk space** (PyTorch ≈ 4 GB, models ≈ 1 GB, LLM 2.5 GB).
- **A headset.** Wired or USB is best. With Bluetooth earbuds, use the phone as the mic (below).
- [Git](https://git-scm.com/download/win) and [Ollama](https://ollama.com/download).

### 1. Get the code

```powershell
git clone https://github.com/anxari-cyber/Voice_Agent.git
cd Voice_Agent\VoiceAI-Agent
```

### 2. Install (the order matters)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# PyTorch with CUDA 12.8 FIRST (supports RTX 50-series). Otherwise pip installs a CPU-only build.
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# Nexa and its libraries
python -m pip install -e ".[dev]"

# The models: Parakeet, Kokoro, Smart Turn, the Voice ID model, an English pronunciation model
python -m bench.download_models

# The language model
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

Only **one** onnxruntime package may be installed. Nexa uses `onnxruntime-directml`, because
the CUDA build of onnxruntime doesn't run on RTX 50-series GPUs yet.

### 3. Settings (optional)

```powershell
copy .env.example .env
```

Every value in `.env.example` is the default, so change only what you need. The useful ones:

| Setting | Default | Meaning |
|---|---|---|
| `VOICEAI_MIC_DEVICE` / `VOICEAI_SPEAKER_DEVICE` | empty | Part of a device name; empty = the Windows default |
| `VOICEAI_PHONE_MIC` | `false` | Use the phone as the mic (see below) |
| `VOICEAI_STARTUP_CHECK` | `true` | Check mic, earbuds and your voice before the first answer |
| `VOICEAI_VOICE_ID` | `true` | Ignore other people once you recorded your voice |
| `VOICEAI_VOICE_ID_THRESHOLD` | `0.25` | Lower it if Nexa ignores you; raise it if it answers others |
| `VOICEAI_MODELS_DIR` | `models` | Put the models on another drive |
| `VOICEAI_LLM_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` | Any Ollama chat model |

All settings, with comments, are in [config/settings.py](VoiceAI-Agent/config/settings.py).

### 4. Start Nexa

Make sure Ollama is running (it starts with Windows after installing), then:

- double-click **`Nexa.cmd`** in the `Voice_Agent` folder, or
- run `.venv\Scripts\nexa` from `VoiceAI-Agent`.

To get a Desktop and Start-menu shortcut with the Nexa icon:
`.venv\Scripts\python -m app.shortcut`.

**The first start** loads the models (about 10–30 s), then runs the startup checks:

1. **Say something**: say any sentence; the screen shows what it heard.
2. **Your voice (only you)**: read the five sentences on the card (about 30 s). This records
   your voice for Voice ID. It's asked once; redo or delete it later in Settings.

Then just talk. Pause briefly when you've finished. Shortcuts: **M** mute, **Esc** stop,
**Ctrl+N** new chat.

Console instead of the window: `talk.cmd` (or `voiceai run`). Listen test, which only shows
what speech recognition heard: `listen.cmd`.

### 5. Optional: your phone as the microphone

Bluetooth earbud mics switch to phone-call quality and speech recognition mishears them. An
Android phone's mic over Wi-Fi is much clearer, and the earbuds stay in high-quality stereo.

1. Install [VB-CABLE](https://vb-audio.com/Cable/) on the PC (needs a restart), and
   [AndroidMic](https://github.com/teamclouday/AndroidMic/releases) on both the PC and the phone.
2. In the AndroidMic PC app: audio device **CABLE Input (VB-Audio Virtual Cable)**, connection
   **WIFI / LAN (TCP)**. Phone and PC must be on the same Wi-Fi.
3. In `.env`: `VOICEAI_PHONE_MIC=true`.

Nexa then starts the AndroidMic PC app itself, shows the address to type into the phone app,
switches the speaker back to your earbuds if VB-CABLE took over, and says a test line in them.
If the phone disconnects, a message tells you to tap **Connect** again.

### Troubleshooting

| Problem | Fix |
|---|---|
| "The language model is not available" | Start Ollama, then `ollama pull qwen3:4b-instruct-2507-q4_K_M` |
| It mishears you a lot | Use a wired or USB headset, or the phone mic. Add names in Settings → *Words Nexa should know* |
| It ignores you | Settings → *Record again*, with the mic you normally use; or lower `VOICEAI_VOICE_ID_THRESHOLD` |
| It answers people behind you | Record your voice (Settings → *Record my voice*); raise the threshold a little |
| Phone shows "connection failed" | Same Wi-Fi on both; restart Nexa (it restarts the PC app); allow AndroidMic in Windows Firewall |
| Which mic/speaker does it use? | `.venv\Scripts\voiceai --list-devices` |
| Slow PyTorch download | Download the `.whl` from `https://download.pytorch.org/whl/cu128/torch/`, then `pip install` the file |

---

## Development, tests and benchmarks

```powershell
cd VoiceAI-Agent
python -m pytest              # 331 tests; no microphone, GPU or .env needed
python -m ruff check .
```

| Command | What it does |
|---|---|
| `python -m bench.conversation_test` | The whole pipeline fed with recorded speech (no mic) |
| `python -m bench.latency_report` | p50 / p95 per stage from `logs/latency.jsonl` |
| `python -m bench.scorecard` | All quality and speed metrics against their targets |
| `python -m bench.live_stt` | Live speech-to-text only |
| `python -m bench.record_commands` | Record your own commands, then `bench.stt_bench` / `bench.stt_bakeoff` for accuracy |
| `python -m bench.bargein_test` | Interruption and echo-cancellation bench |

More reference (every setting, the UI protocol, tool commands):
[VoiceAI-Agent/README.md](VoiceAI-Agent/README.md) and [ui/PROTOCOL.md](VoiceAI-Agent/ui/PROTOCOL.md).
The plan and the history of every measurement: [plan_v3_roadmap.md](plan_v3_roadmap.md),
[implementation.md](implementation.md).

---

## Limits of this MVP

- **Talk only.** Nexa answers questions and explains things. It can't open apps, browse the web,
  read files, check the time or set reminders yet, and it says so when asked.
- **English only**, and **Windows only** (device handling uses Windows audio APIs).
- **Its knowledge is the model's own** (Qwen3-4B), so it can be out of date or wrong on details.
  The pages in `knowledge/` are used for recognising names, not yet for answering.
- **Voice ID has a small margin.** In live tests your sentences scored 0.30–0.79 and other voices
  0.08–0.23. Record your voice with the mic you really use.
- **Bluetooth earbud mics are poor** for speech recognition. Use them for listening only.
