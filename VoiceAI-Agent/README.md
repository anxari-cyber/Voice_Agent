# Nexa

**Nexa** is a private, low-latency voice assistant for Windows. Everything runs on your own PC
with open-source models: no cloud APIs and no API keys, and it works offline after setup.
You can interrupt it by talking, or with the **Stop** button.

**New here? Start with the [main README](../README.md)**: what Nexa is, how it works, the
whole stack and how to install it. This file is the detailed reference.

- **Plan:** [../plan_v3_roadmap.md](../plan_v3_roadmap.md)
- **Measured results so far:** [../implementation.md](../implementation.md)

## Start Nexa

- **Double-click "Nexa" on your Desktop** (or find it in the Start menu), or
- run `.\Nexa` in the `Voice_agent` folder.

A loading screen shows the startup (about 10 s). Then just talk. The window shows:

- **the orb:** listening (calm), hearing you (brighter), thinking (spinning), speaking (pulsing);
- **live captions** of what you say and what Nexa answers, plus the conversation on the right;
- **the mic and speaker in use** with a level meter, and the response time of the last answer
  (hover it for the breakdown);
- **controls:** **Mute** (M), **Stop** speaking (Esc), **New chat** (Ctrl+N);
- **Settings** (gear icon): voice, speaking speed, how long to wait after you stop talking,
  dark/light theme. They are saved in `config/ui_settings.json`.

To recreate the shortcuts: `.venv\Scripts\python -m app.shortcut` (remove them: `--remove`).
The console version is still available: `.\talk` (or `voiceai run`).

## How it works

```
Mic → echo canceller → Silero VAD → Parakeet STT (live) → Smart Turn + Voice ID → Qwen3-4B via Ollama (streaming)
                                                              ↓
            Speaker ← Kokoro TTS (per clause) ← clause chunker
```

| Part | Model | Runs on | Measured |
|---|---|---|---|
| Voice activity detection | Silero VAD v6 (bundled in `voice/assets/`) | CPU | < 1 ms per 32 ms window |
| Speech-to-text | NVIDIA Parakeet TDT 0.6B v2 (int8 ONNX) | CPU | 65–130 ms per utterance |
| LLM ("Voice Brain") | Qwen3-4B-Instruct-2507 Q4_K_M via Ollama | GPU | 120 tokens/s |
| Text-to-speech | Kokoro-82M (PyTorch) | GPU | 56–72 ms per clause |
| Turn detection | Smart Turn v3.2 (ONNX) | CPU | a few ms per pause |
| Voice ID | 3D-Speaker CAM++ (ONNX) | CPU | ≈ 40 ms per sentence |
| Echo cancellation | WebRTC AEC3 (LiveKit APM) | CPU | 10 ms frames |

Tested on an RTX 5050 8 GB (Blackwell), a Ryzen 5 7500F, 32 GB RAM and Windows 11.

## Install

You need **Python 3.10–3.12**, **[Ollama](https://ollama.com/download)**, and about **6 GB** of
free disk space (PyTorch ≈ 4 GB, models ≈ 1.3 GB, LLM 2.5 GB).
The **order matters**. Follow these steps exactly:

```powershell
cd VoiceAI-Agent
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 1. PyTorch with CUDA 12.8 FIRST. It supports RTX 50-series GPUs.
#    Without this step pip installs a CPU-only torch from PyPI.
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. The project and its dependencies
python -m pip install -e ".[dev]"

# 3. Models (Parakeet, Kokoro, Smart Turn, and a small English model for pronunciation)
python -m bench.download_models

# 4. The LLM
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

**Why onnxruntime-directml?** The CUDA build of onnxruntime can't run on RTX 50-series GPUs
yet. DirectML works on any Windows GPU. Only **one** onnxruntime package may be installed at a
time.

**Slow download from download.pytorch.org?** Download the `.whl` file for your Python version
from `https://download.pytorch.org/whl/cu128/torch/` with any download manager, then run
`python -m pip install path\to\torch-...whl`.

### Optional: Whisper as a backup STT engine

```powershell
python -m pip install -e ".[whisper]"
# faster-whisper pulls in the plain "onnxruntime" package. Put DirectML back:
python -m pip uninstall -y onnxruntime onnxruntime-directml
python -m pip install onnxruntime-directml
```

Then set `VOICEAI_STT_ENGINE=whisper` in `.env`.

### Settings

Copy `.env.example` to `.env`. Every value in it is the default, so only change what you need.
Useful ones:

- `VOICEAI_MIC_DEVICE` / `VOICEAI_SPEAKER_DEVICE`: part of a device name, or an index. Leave
  them empty to use the Windows default.
- `VOICEAI_MODELS_DIR`: put the models on another drive, e.g. `D:/voiceai/models`.

**Use a wired headset if you can.** A Bluetooth headset's microphone switches to phone-call
quality, which causes wrong words. Headphones also stop the agent from hearing, and
interrupting, its own voice.

### Your phone as the microphone (Bluetooth earbuds for listening)

Earbud mics are too muffled for speech recognition (measured 2026-12-15: every recogniser
misheard them). An Android phone's mic is much clearer, and the earbuds stay in stereo mode.

1. On the PC: install [VB-CABLE](https://vb-audio.com/Cable/) (a virtual microphone) and the
   [AndroidMic](https://github.com/teamclouday/AndroidMic/releases) PC app. Install the
   AndroidMic app on the phone (same release page).
2. In the AndroidMic PC app: audio device **CABLE Input (VB-Audio Virtual Cable)**, connection
   **WIFI / LAN (TCP)**, and turn on auto-connect. Phone and PC on the same network.
3. In `.env`: `VOICEAI_PHONE_MIC=true`. Nexa then listens only to "CABLE Output" (never to the
   earbuds' mic) and starts the AndroidMic PC app itself.

Every start, after the models load, Nexa checks (`VOICEAI_STARTUP_CHECK`, on by default):
**Phone microphone** (shows the address to type into the phone app until the phone streams),
**Earbuds** (makes them the speaker if VB-CABLE took over, and says a test line in them) and
**Say something** (shows what it heard). Then it answers normally. **Skip** starts without waiting.

### Only my voice (Voice ID)

Noise suppression removes noise, not voices, so someone talking behind you could start or
interrupt a turn. With Voice ID, Nexa compares each sentence with your recorded voice and
ignores other people (a toast says *Ignored … (not your voice)*). Speech during an answer
still pauses Nexa while it listens: if it is you, Nexa stops and answers you; if it is someone
else (or Nexa's own voice leaking into the mic), it continues the answer where it paused.

- **Record my voice**: on the first start (step *Your voice*) or in Settings. Read the five
  sentences shown (about 30 seconds). Record it with the mic you normally use.
- The profile is `config/voice_profile.json`: a list of numbers describing your voice, kept on
  this PC and out of git. **Forget my voice** in Settings deletes it; the *Only my voice* switch
  turns the check off.
- It runs on the CPU in about 40 ms, during the pause after you speak, so answers are not slower.
- Every turn logs its score (`voice` in `logs/latency.jsonl`, and in saved utterances). If Nexa
  ignores you, lower `VOICEAI_VOICE_ID_THRESHOLD` (default 0.25); if it still answers others,
  raise it. Turns under 1 s ("Stop.") use `VOICEAI_VOICE_ID_SHORT_THRESHOLD` (0.25; measured
live: you 0.30 and up, voices behind you 0.23 and below).
- Model: 3D-Speaker CAM++ (Apache-2.0), downloaded by `python -m bench.download_models`.

## Talk to the agent

From the `Voice_agent` folder (one level up), run:

```powershell
.\talk
```

Or double-click `talk.cmd`. The first start takes a while: it loads the models and warms them up.
When it says **Ready**, just speak. The agent answers out loud, and after each answer it listens
again. Press **Ctrl+C** to quit.

- Pause briefly when you've finished (0.5 s for a complete sentence; Smart Turn waits longer
  when the sentence sounds unfinished).
- Talk while it speaks to interrupt it: it pauses, listens, then stops for a real question or
  continues after "okay", its own echo, or someone else's voice.
- **Devices are automatic.** The agent uses the Windows default mic and speaker (Settings →
  System → Sound), checks that audio really flows, and switches by itself when you connect or
  disconnect a headset (wired, USB or Bluetooth). To see what it would pick, run
  `.venv\Scripts\voiceai --list-devices`. Forcing a device (`VOICEAI_MIC_DEVICE`,
  `VOICEAI_SPEAKER_DEVICE` in `.env`) is optional.

## Tools

```powershell
python -m app.main --list-devices     # show microphones and speakers
python -m bench.live_stt              # live speech-to-text only
python -m bench.conversation_test     # the whole pipeline fed by recorded speech (no mic needed)
python -m bench.record_commands --label wired   # record your 30 commands for the WER test
python -m bench.stt_bench wired       # WER on your recordings
python -m bench.latency_report        # p50 / p95 per stage from logs/latency.jsonl
```

## Development

```powershell
python -m pytest        # no microphone or .env needed
python -m ruff check .
```

Third-party files and model licenses: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
