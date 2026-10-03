# Implementation Plan — Low-Latency Local Voice Agent

This file is the step-by-step guide we follow. Architecture: see [plan_v2_low_latency.md](plan_v2_low_latency.md).
Each phase has a **Done when** check. We do not start the next phase until it passes.

## What's on the PC now (checked 2026-09-26)

| Item | Status |
|---|---|
| Python venv | 3.10.11 |
| faster-whisper 1.2.1 + ctranslate2 4.8.2 | ✅ installed, **CUDA works** (1 device) |
| faster-whisper `small.en` model | ✅ downloaded |
| Silero VAD v6 ONNX | ✅ already bundled inside faster-whisper (`faster_whisper/assets/silero_vad_v6.onnx`), no download needed |
| onnxruntime 1.23.2 | ✅ installed, **CPU only** (no GPU provider) |
| sounddevice 0.5.6, numpy 2.2.6, httpx | ✅ |
| **Ollama 0.33.3** | ✅ installed. Models: `qwen3:14b`, `qwen2.5vl:7b` |
| **Qwen3-4B-Instruct-2507** | ❌ **not installed**. Available as `qwen3:4b-instruct-2507-q4_K_M` (2.5 GB) |
| llama-server (llama.cpp) | ❌ not installed, and not needed (see LLM decision) |
| Parakeet, Kokoro, smart-turn | ❌ not installed |
| GPU / driver | RTX 5050 (Blackwell, sm_120), driver CUDA 13.1 |
| Free disk on C: | ⚠️ **29 GB** |

## Tool decisions

| Part | Choice | Why | Backup |
|---|---|---|---|
| **STT** | **NVIDIA Parakeet-TDT-0.6B-v2** (English) via `onnx-asr` | More accurate *and* much faster than Whisper for English. TDT decoding has no beam search and no hallucination loops, and it gives word timestamps. | faster-whisper `small.en`, already installed and working on CUDA |
| **TTS** | **Kokoro-82M** via **PyTorch (CUDA 12.8)** *(changed in Phase 0: onnxruntime can't run Kokoro on the RTX 5050 GPU)* | Natural, human-like voice at a very small size (82M), fast, with a streaming API (`create_stream`). Piper is faster on CPU but sounds robotic. | Piper |
| **LLM** | **Qwen3-4B-Instruct-2507, Q4_K_M, via Ollama** | Ollama is already installed and runs llama.cpp inside. It streams, `keep_alive` keeps the model in VRAM, and closing the HTTP stream cancels generation (needed for barge-in). It's non-thinking, so it answers quickly. | llama-server, only if the benchmark shows Ollama's time to first token is over 150 ms |
| VAD | Silero v6 (already bundled) | Already on disk | none |
| Turn detection | Pipecat smart-turn v3 (ONNX, small) | Semantic end-of-turn detection, local | silence-only rule |

**Known risk: GPU support for onnxruntime on the RTX 50 series.**
- The official `onnxruntime-gpu` wheels have historically lacked sm_120 (Blackwell) kernels. See [onnxruntime #26177](https://github.com/microsoft/onnxruntime/issues/26177) and [#27875](https://github.com/microsoft/onnxruntime/issues/27875).
- Parakeet and Kokoro both run on onnxruntime, so Phase 0 **tests this first** and picks the fastest option that works:
  1. `onnxruntime-gpu` (CUDA)
  2. `onnxruntime-directml` (any GPU on Windows)
  3. CPU int8
- The winner is written to `.env`. Phase 3 has a benchmark gate: if Parakeet on this PC can't beat faster-whisper on CUDA, we use faster-whisper.

**Disk:**
- The voice stack needs about 5–6 GB.
- The Worker model in Phase 9 (Qwen3-Coder-30B-A3B, ~19 GB) would leave very little free space. Before Phase 9, free space or delete unused Ollama/HF models, e.g. `qwen2.5vl:7b` (6 GB), with the user's OK.

---


## Working rules

1. **One phase at a time.** A phase is finished only when its **Done when** check passes.
2. **Git:** create a branch `feature/low-latency-voice` from `main`. Commit after each step with a clear message. Ask the user before pushing.
3. **Every step:** code → `pytest` → `ruff check` → a short manual run.
4. **Every component sits behind a small interface** (`STT`, `TTS`, `LLM`, `VAD`), so it can be swapped by changing `.env` only.
5. **Everything is local.** Gemini is removed from the pipeline in Phase 4.
6. **Every phase that affects speed records numbers** in `logs/latency.jsonl`. Results go into a "Results" table at the bottom of `implementation.md`.

## Phase 0: Setup and verification

**0.1 Create the branch**
- Create `feature/low-latency-voice`.

**0.2 Install the LLM**
- Run `ollama pull qwen3:4b-instruct-2507-q4_K_M`.
- Test it: `ollama run … "hi"`, then `ollama ps` should show it at 100% GPU.

**0.3 GPU check for onnxruntime**
- Write `bench/check_onnx_gpu.py`, which lists providers and runs a small model on each.
- Try the three options in order:
  1. Swap `onnxruntime` → `onnxruntime-gpu`. They can't both be installed, and `onnxruntime-gpu` also includes CPU.
  2. If CUDA fails on sm_120, try `onnxruntime-directml`.
  3. Otherwise stay on CPU.
- Record the winner.

**0.4 Install the packages and models**
- Packages: `onnx-asr[hub]` and `kokoro-onnx`.
- Downloads:
  - Parakeet v2 model (via `onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2")`; confirm the exact name, and the int8 variant if we're on CPU)
  - `kokoro-v1.0.onnx` + `voices-v1.0.bin` → `models/kokoro/`
  - smart-turn v3 ONNX → `models/smart_turn/`
- Add all of them to `pyproject.toml`. Remove `google-genai` in Phase 4.

**Done when:** every model loads once in a Python shell without errors, and the GPU/CPU result is noted.

## Phase 1: Fixes, mic selection, latency logging (R0)

**1.1 Mic selection** in `voice/audio_devices.py`
- Default is the Windows default input.
- Add an optional `VOICEAI_MIC_DEVICE` (name or index) and `VOICEAI_SPEAKER_DEVICE`.
- When a device appears under several host APIs, prefer WASAPI.
- If the chosen device is missing, show a clear warning and fall back to the default.
- Add a `--list-devices` command.
- Remove the hardcoded "AirPods Pro".

**1.2 Fix the `main.py` crash**
- Remove `ollama_url`.
- `voiceai` becomes the real entry point: `voiceai run`, `voiceai --list-devices`.

**1.3 Transcriber fixes**
- Make the segment filter match faster-whisper's own rule: drop a segment only if `no_speech_prob` is high **and** `avg_logprob` is low.
- Only fall back to CPU on CUDA-specific errors.

**1.4 Latency logging** in `metrics/latency.py`
- Log events with `time.perf_counter()` → `logs/latency.jsonl`.
- Add `bench/latency_report.py`, which prints p50/p95 for each stage.

**1.5 Settings**
- Add all new keys to `config/settings.py` and `.env.example`.
- Make tests independent of the user's `.env`.

**Done when:**
- `voiceai --list-devices` works.
- `voiceai run` works with any mic.
- The baseline latency of the current pipeline is recorded.
- Tests pass.

## Phase 2: Full-duplex audio + VAD + instant stop (R1)

**2.1 Audio I/O** in `voice/audio_io.py`
- One long-running mic `InputStream` and one speaker `OutputStream`, both open at the same time.
- 16 kHz mono, 20 ms frames (320 samples), WASAPI.

**2.2 VAD** in `voice/vad.py`
- Silero v6 ONNX (the bundled file), fed with the 512-sample windows Silero expects.
- Emits `speech_start` and `speech_end` events.
- Noise calibration happens once at startup.

**2.3 Player** in `voice/playback.py`
- Queue-based.
- `stop()` empties the queue within one audio callback (~20 ms).
- Counts the samples actually played, needed later for context repair.

**2.4 Demo** `bench/bargein_demo.py`
- Plays a long WAV. Talking into the mic stops it.

**Done when:** stop latency is **< 150 ms** over 20 tries, measured from `bargein_detected` to `playback_stopped`.

## Phase 3: STT, Parakeet streaming (R2)

**3.1 Interface** `voice/stt.py`
- `STT` interface with `feed(frames)`, `partial()` and `final()`.
- Two implementations: `ParakeetSTT` and `WhisperSTT` (the existing code, wrapped).

**3.2 Streaming**
- While you speak, decode the growing buffer every ~300 ms to produce partial text.
- At `speech_end`, run the final decode.

**3.3 Benchmark** `bench/stt_bench.py`
- The user records 30 of their own commands into `bench/data/` (a script helps).
- Compare Parakeet and Whisper on accuracy (WER), final latency and VRAM.

**Done when:**
- Final text arrives **< 100 ms** after speech ends, and WER is **< 8%**.
- The winner is set in `.env` (`VOICEAI_STT_ENGINE`).

## Phase 4: Voice Brain LLM + conversation memory (R3)

**4.1 LLM client** `agent/llm.py`
- Streaming client for Ollama `/api/chat`.
- Reuses one persistent `httpx.Client`.
- `keep_alive: -1` keeps the model loaded.
- `think: false`.
- Can be cancelled: closing the stream stops generation.
- Pre-warms the model at startup.

**4.2 Prompt builder** `agent/prompt.py`
- Combines the system rules (short, speakable answers, no markdown), the last N turns, and the new message.
- The system prompt stays identical every time, so Ollama/llama.cpp can reuse the cached prefix.

**4.3 Memory** `agent/memory.py`
- Conversation history.
- `truncate_last_assistant(spoken_text)` keeps only what was actually spoken, for barge-in.

**4.4 Clean-up**
- Remove Gemini: `agent/gemini_client.py`, the `google-genai` dependency and its settings.
- Update the tests.

**4.5 Benchmark** `bench/llm_bench.py`
- Measures time to first token (TTFT) and tokens per second over 30 prompts.

**Done when:** TTFT is **< 150 ms** with a warm model, and speed is **> 60 tok/s**. If not, try llama-server.

## Phase 5: TTS, Kokoro streaming + clause chunker (R4)

**5.1 Interface** `voice/tts.py`
- `TTS` interface with `synthesize_stream(text)` → audio chunks.
- `KokoroTTS` (default voice `af_heart`, resampled to the output device rate).
- `PiperTTS` is a later backup.

**5.2 Clause chunker** `pipeline/chunker.py`
- Cuts the token stream at `. ! ? , ; :`.
- Minimum ~4 words, and the first chunk is kept short to speed up first audio.

**5.3 Benchmark** `bench/tts_bench.py`
- First audio for a 6-word clause, real-time factor, and the user's 1–5 score for how natural it sounds.

**Done when:** first audio is **< 120 ms** and the voice quality score is **≥ 4**.

## Phase 6: The full streaming pipeline (R5)

**6.1 Event bus** `pipeline/bus.py`
- asyncio queues with typed events:
  - `SpeechStart`, `SpeechEnd`, `PartialText`, `FinalText`
  - `LLMToken`, `Clause`, `AudioChunk`
  - `BargeIn`

**6.2 Orchestrator** `pipeline/orchestrator.py`
- State machine: LISTENING → THINKING → SPEAKING → LISTENING.
- Each stage runs as its own asyncio task.
- Blocking model calls go through `run_in_executor`.

**6.3 Entry point**
- `voiceai run` starts one long-running process. Models load once.

**6.4 Test** `bench/conversation_test.py`
- Plays 50 pre-recorded turns through VB-Cable (a virtual audio cable) so results are repeatable.

**Done when:** latency from stopping speaking to first audio is **p50 < 800 ms** over 50 turns.

## Phase 7: Turn detection + barge-in + context repair (R6)

**7.1 Turn detector** `voice/turn_detector.py`
- Combines VAD silence (~200 ms) with smart-turn.
- If the sentence isn't finished, waits up to ~700 ms.

**7.2 Barge-in** `pipeline/bargein.py`
- While SPEAKING, if the user speaks for ≥150–200 ms and the first partial contains real words:
  - `player.stop()`,
  - cancel the LLM stream,
  - clear the TTS queue.
- Then:
  - `memory.truncate_last_assistant(played_text)`,
  - go back to LISTENING.

**7.3 Played-text tracking**
- Map played samples to their clause, so we know exactly what was said.

**Done when:** in 20 scripted interruptions:
- 100% stop in **< 150 ms**,
- **0** false interruptions from the agent's own voice (with headphones),
- follow-up answers are correct.

## Phase 8: Latency tricks (R7)

**8.1 Speculative LLM start**
- Start the LLM when the pause begins. Cancel it if the user keeps talking.

**8.2 Filler cache**
- Pre-synthesise acknowledgements ("Okay, checking that…") at startup.

**8.3 Keep-warm pings and threshold tuning**
- Tune thresholds using the latency data.

**Done when:** p50 is **< 600 ms**.

## Phase 9: Worker Agent (R8, planned in detail when we get here)

- OpenHands SDK and a coding model running in the background.
  - Qwen3-Coder-30B-A3B if disk space allows. Otherwise the already-downloaded `qwen3:14b`.
- Tools: files, terminal, git, tests.
- Permissions: Level 1/2/3, with voice confirmation.
- Progress events are spoken by the Voice Brain.

**Done when:** voice latency p95 is unchanged while the Worker runs.

## Phase 10 and later

- Long-term memory, GUI, advanced tools.

## Results (filled in during implementation)

| Phase | Metric | Target | Measured |
|---|---|---|---|


| 0 | Qwen3-4B placement | 100% GPU | ✅ 100% GPU, 3.2 GB VRAM |
| 0 | Qwen3-4B generation speed | > 60 tok/s | ✅ 120 tok/s |
| 0 | Qwen3-4B warm prompt processing | — | 11 ms (cold load 9.4 s, once at startup) |
| 0 | onnxruntime CUDA on RTX 5050 | works | ❌ session loads, but the first Conv fails in cuDNN and silently falls back to CPU |
| 0 | onnxruntime DirectML on RTX 5050 | works | ✅ works for Parakeet. ❌ Kokoro fails (ConvTranspose error) |
| 0 | **Parakeet v2 int8, DirectML** (3.4 s clip) | < 100 ms | ✅ **74 ms**, perfect transcript |
| 0 | Parakeet v2 int8, CPU | — | 104 ms, perfect transcript |
| 0 | faster-whisper small.en, CUDA | — | 108 ms, perfect transcript |
| 0 | Kokoro ONNX fp32, CPU, 6-word clause | < 120 ms | ❌ 307 ms (int8 is worse: 1120 ms) |
| 0 | Smart Turn v3.2 (CPU) | loads | ✅ input `[batch, 80, 800]` mel features |
| 0 | **Kokoro-82M, PyTorch 2.11 + CUDA 12.8, GPU**, 6-word clause | < 120 ms | ✅ **61 ms** ("Sure." 56 ms, 9-word sentence 72 ms) |
| 0 | Kokoro-82M PyTorch, CPU, 6-word clause | — | 455 ms |
| 0 | Kokoro VRAM | — | 663 MB |

### Phase 0 notes

- `onnxruntime-directml` replaces the CPU `onnxruntime` package. Only one onnxruntime package can be installed at a time.
- `kokoro-onnx` is installed with `--no-deps` so it doesn't pull the CPU `onnxruntime` back in. Its other dependencies (`espeakng-loader`, `phonemizer-fork`) are installed separately.
- Parakeet starts with the **int8** model (~670 MB) because the fp32 model is 2.4 GB. If int8 isn't fast enough on DirectML, Phase 3 downloads fp32.
- **Decision (user):** Kokoro sounds much more natural than Piper, so we keep Kokoro and run it through **PyTorch CUDA 12.8**, which supports Blackwell (sm_120). This costs a ~3 GB download.
- **STT confirmed:** Parakeet on DirectML beats faster-whisper on CUDA. faster-whisper stays as the backup.
- Silero VAD stays on the CPU (0.08 ms per frame, which is faster than the GPU for such a tiny model).

### Phase 2 results

| Phase | Metric | Target | Measured |
|---|---|---|---|
| 2 | Silero VAD streaming on test clip (speech 1.00–2.96 s) | detects 1 segment | ✅ start 1.12 s, end 2.91 s, same result for any block size |
| 2 | `player.stop()` → silence at sound card (real WASAPI speaker) | — | ✅ 3–19 ms (10 tries) |
| 2 | Stop → silence heard (incl. 40 ms WASAPI buffer) | < 150 ms | ✅ ~45–60 ms |
| 2 | Live barge-in with a real mic (`bench/bargein_demo.py`, 20 tries) | < 150 ms | ⏳ needs a microphone |

- On top of the stop time, the VAD needs ~160 ms of real speech before it counts as an interruption, so coughs and clicks don't stop the agent. That window is tuned in Phase 7.
- PyTorch download (for Kokoro on the GPU) is very slow (~25 KB/s from download.pytorch.org). It's resumable, saved to `C:\Users\ZAH\Downloads\voiceai-wheels\`. Until it arrives, the demos use Kokoro on the CPU.

### Phase 3 progress (STT)

| Phase | Metric | Target | Measured |
|---|---|---|---|
| 3 | Parakeet on DirectML, real utterances (varying length) | — | ❌ 300–390 ms per utterance (Phase 0's 74 ms didn't hold up) |
| 3 | **Parakeet on CPU**, real utterances | < 100 ms | ✅ 65–130 ms → **CPU is the default**, which also keeps the GPU free |
| 3 | Live: speech end → final text (incl. 200 ms VAD wait), AirPods | < 300 ms | ✅ p50 270 ms, p95 568 ms (10 turns) |
| 3 | Accuracy with the AirPods Bluetooth mic | WER < 8% | ❌ many wrong words. Causes found below |

**Accuracy problems found and fixed:**
1. **Sentences were split at 200 ms pauses**, so each fragment was guessed without context. Fix: a pause shorter than 0.7 s is joined back into the same sentence (`StreamingSTT.resume`). The decode still starts after 200 ms, so speed is unchanged.
2. **The start of speech was sometimes cut off.** Fix: pre-roll raised from 300 to 500 ms.
3. **The audio clips** (peak 1.00) on loud speech. Fix: set the Windows mic input volume to about 70%.
4. **The Bluetooth hands-free mic** gives phone-call quality audio. A wired headset is recommended.

## Roadmap v3 results

| Step | Metric | Target | Measured |
|---|---|---|---|
| 0 | Clean install in a fresh venv following the README | works | ✅ torch `2.11.0+cu128`, CUDA True. Only `onnxruntime-directml` installed. DirectML available. 23 passed, 1 skipped |
| 0 | Free space on C: | — | 8.3 GB → 58.0 GB (Ollama → `D:\Ollama\Models`, HF → `D:\huggingface`, caches purged) |
| 0 | LLM cold load from D: (HDD) | — | 30.2 s (was 9.4 s from the C: SSD). Startup only; warm 119 tok/s |
| 1.1 | `LatencyLog.mark()` p50 | < 50 µs | ✅ **0.4 µs** (was 137 µs) |
| 1.1 | `mark()` worst call over 20k calls | — | ~300 µs (was 118,689 µs: a file-write stall on the hot path) |
| 1.1 fix | Writer thread survives a bad record (`np.float32`, custom objects, a broken timestamp) | — | ✅ numpy scalars → numbers, anything else → str, an unformattable record → `format_error` line |
| 1.2 | LLM warm TTFT (first **non-empty** chunk), 30 turns with growing history | < 150 ms | ✅ **p50 56 ms**, p95 77, max 104 |
| 1.2 | Generation speed | > 60 tok/s | ✅ **95 tok/s** p50, min 91 (history ~1.7k tokens) |
| 1.2 | Prompt prefix cache (`prompt_eval_cached_count`) | reused | ✅ 30/30 turns. Last turn 1718/1737 prompt tokens cached |
| 1.2 | Token estimate vs real `prompt_eval_count` | ≥ 1 (safe) | ✅ 1.37–1.41× (conservative) |
| 1.2 | `think: false` | no thinking | ✅ no `thinking` field, no `<think>` text |
| 1.2 | Cancel after 5 tokens → GPU | idle | ✅ control 96% busy → **6% mean** 0.2–1.5 s after cancel. Ollama log `stop: cancel task` |
| 1.2 | New request right after a cancel (`OLLAMA_NUM_PARALLEL=1`) | not delayed | ✅ TTFT 52 ms vs 56 ms normal |
| 1.2 | Warm-up with the real options (stops after the first token) | — | 223 ms with the model already loaded |
| 1.2 fix | Overlapping streams, only the first cancelled | independent | ✅ per-request `OllamaStream` handles. The second stream finishes all 50 tokens |
| 1.2 fix | Self-calibrating token estimate (`prompt_eval_count`) | never under-counts | ✅ estimate/real went 1.70 → 1.11 over 30 turns (min 1.09). Learned 3.9 chars/token, capped at 4.0 |
| 1.2 fix | First-token timeout | ~10 s | ✅ 10 s (httpx read timeout per request). Warm-up gets 120 s for cold loads from the HDD |
| 1.2 exp | `OLLAMA_FLASH_ATTENTION=1` (clean restart, 100% GPU) | improve? | ❌ no change: TTFT 63 ms, 94 tok/s. **Not kept** |
| 1.2 exp | Flash attention + `OLLAMA_KV_CACHE_TYPE=q8_0` | improve? | ❌ 62 ms, **90 tok/s** (−4%), −250 MB VRAM. **Not kept** (option if VRAM gets tight later) |

- **Lesson:** stopping `ollama.exe` leaves its `llama-server.exe` runners alive and holding VRAM. The next runner then lands 66% on the CPU (16 tok/s). Always stop `llama-server` too when restarting Ollama.
| 1.3 | Kokoro first audio (text → first chunk, G2P + model + trim), GPU alone | < 120 ms | ✅ **43–75 ms** ("Okay." 43, 9-word sentence 75). RTF 0.02–0.05 |
| 1.3 | Kokoro first audio while the LLM generates (same GPU) | < 120 ms | ❌ **147–258 ms** (up to +183 ms). LLM 94 → 73 tok/s meanwhile |
| 1.3 | Kokoro cold first call → after `warm_up()` | — | 908 ms → 48 ms (warm-up itself 194 ms) |
| 1.3 | Leading / trailing silence in Kokoro output | trim | was 286–405 ms / 407–524 ms. Now trimmed to 15 / 40 ms plus a punctuation pause (60–300 ms) |
| 1.3 | End to end: text ready → LLM → chunker → Kokoro → first block played (5 answers) | — | p50 **462 ms**, max 555 ms (includes the idle-GPU TTFT penalty and GPU contention) |
| 1.3 | Gaps between clauses | none | ✅ **0 starved blocks, 0 underflows** over 89 s of speech |
| 1.3 | `TTSWorker.cancel()` | within 1 chunk | ✅ 0 chunks after cancel (chunk = 40 ms) |
| 1.3 | Resampling to the 48 kHz device | — | WASAPI `auto_convert` works. The stateful resampler stays a tested fallback |
| 1.3 | torch CPU threads | limited | 2 (setting `VOICEAI_TTS_TORCH_THREADS`) |
| 1.3 | LLM TTFT after ≥ 10 s GPU idle, without / with a 150 ms nudge | — | 155–228 ms / **34 ms** |

### Before Step 1.4: where the 462 ms go (text ready → first sound)

"text ready" = the `stt_final` moment: the final user transcript exists and the LLM request goes out. VAD and STT come before it.
5 prompts per variant, 8 s GPU idle before each (like the user talking). Speaker: the 48 kHz monitor over WASAPI.

| Stage | auto_convert, no nudge | auto_convert, nudge | our resampler, no nudge | our resampler, nudge |
|---|---|---|---|---|
| A. TTFT | 163 | **35** | 136 | 44 |
| B. Chunker wait (tokens until clause 1 is complete) | 98 | 75 | 87 | 66 |
| C. TTS clause 1 (LLM still generating on the GPU) | **223** | **192** | 197 | 200 |
| D. Queue → sound-card callback | 8 | 16 | 9 | 5 |
| E. Output latency (`stream.latency`) | 40 | 40 | 40 | 40 |
| **Heard, p50 (ms)** | **525** | **355** | 509 | 355 |

- **Decision:** keep WASAPI `auto_convert` (same latency as our resampler, 0 underflows, no Python CPU cost, better quality than linear interpolation). `StatefulResampler` stays as the fallback.
- **The nudge** saves ~170 ms (all in TTFT). **C** is now the largest stage: ~130 ms of it is GPU contention → plan amendment #12.
- **"Prefer maximum performance"** (NVIDIA Control Panel): idle TTFT after 10 / 20 s is 117 / 156 ms (was 169 / 155), and the GPU still drops to P8. No measurable effect; the nudge still works (43–45 ms).
- **Open issue:** one LLM request today got no response headers for 10 s. The first-token timeout caught it. Ollama's log shows the request never reached a slot. Not reproduced in 18 follow-up tries, with or without `nvidia-smi` beforehand (≈ 1 in 70 requests today).

### Step 1.4 results (STT tail decoding)

| Step | Metric | Target | Measured |
|---|---|---|---|
| 1.4 | Parakeet CPU full decode, 3 / 5 / 8 / 12 / 16 / 20 / 30 s (amendment #4) | — | 98 / 135 / 209 / 310 / 409 / 527 / 1029 ms (~26 ms per second of audio). Tail decoding is needed from ~4 s on |
| 1.4 | Final after speech end, 3.1 s utterance (real-time feed, 200 ms VAD silence) | < 100 ms | ✅ p50 66, max 69 ms |
| 1.4 | Final after speech end, 20.5 s utterance | < 100 ms | ✅ p50 72, max 73 ms (full re-decode: 514 ms) |
| 1.4 | Worst case: `finish()` right at the last word, 3.1 / 20.5 s | < 100 ms | ✅ max 67 / 64 ms |
| 1.4 | WER, 20.5 s synthetic speech, streaming vs full decode | not worse | ✅ 0.0% / 0.0% |
| 1.4 | WER, 30 synthetic commands (Kokoro voice), streaming vs full decode | < 8%, not worse | ⚠️ **4.6% vs 3.7%** (one phrase: "a REST API" → "arrest API"). With `trim_after = 3.0 s`: 3.7% = 3.7%, but worst-case final 107 ms |
| 1.4 | CPU threads for the partial engine (worst-case final over 16 runs) | — | all threads 95–224 ms → **3 threads 73 ms** |
| 1.4 | WER on the user's own recordings (wired / AirPods) | < 8% | ⏳ needs recordings (`bench.record_commands`) |

**Bugs found and fixed along the way** (each one first showed up as a WER jump on real Parakeet output):
1. Words duplicated at cut points ("check check"). Parakeet timestamps lag word onsets → **overlap anchor** of 2 confirmed words.
2. The anchor matched a different "the" → match the **whole anchor sequence near its time**, and keep confirmed words if it isn't found.
3. Spelling changes between decodes ("Arrest" / "AREST") → **fuzzy anchor matching** (≥ 0.75 similarity).
4. A wrong word confirmed at the end of the audio ("3.5" for "three point four") → confirm a word only once the **next word has started ≥ 0.3 s before the end**.
5. "settings .py" → **`join_words()`** attaches punctuation-led tokens, like the decoder's own text.

### Step 1.5 results (end-to-end conversation loop)

Scripted conversation (`bench/conversation_test.py`): the real pipeline (VAD, Parakeet, Qwen3-4B, Kokoro, real speaker at gain 0), with a file "mic" speaking the 30 synthetic commands in real time. "heard" = real end of speech → first audio block at the sound card (the WASAPI output latency, ~40 ms, comes on top). The turn commits after the 700 ms join window (speculation comes in Step 1.6).

| Run | Turns | heard p50 / p95 | STT final* | join wait | LLM 1st token | TTS 1st audio | underflows / gaps |
|---|---|---|---|---|---|---|---|
| Baseline (first clause ≤ 6 words, nudge at speech start) | 10 | 1069 / 1287 | 284 | 426 | 51 | 288 | 0 / 0 |
| #12: first clause ≤ 3 words | 10 | 1069 / 1219 | 282 | 424 | 99 | **253** | 0 / 0 |
| #12: nudge off | 10 | **1239** / 1320 | 288 | 425 | **228** | 307 | 0 / 0 |
| **L8 GIL check: 10.5 minutes non-stop** | 32 | 1185 / 1313 | 272 | 438 | 169 | 308 | **0 / 0** |
| **Final: nudge at speech start + end** | 20 | **1068 / 1115** | 267 | 441 | **49** (p95 64) | 302 | 0 / 0 |

\* "STT final" includes the VAD's 200 ms end-of-speech wait.

- **Nudge:** worth ~170 ms in the real turn (LLM first token 228 → 51 ms). One kick at speech start cooled down again before long commands (nudge → LLM request ≥ 3.2 s: TTFT 208–225 ms), so it now also kicks at speech end: p50 49 / p95 64 ms.
- **First clause ≤ 3 words:** TTS first audio −35 ms, no change in the total. Kept at 6 until the user has listened (choppiness).
- **Kokoro fp16:** `.half()` fails (Kokoro creates fp32 tensors internally). Under autocast it's the same speed or slower (53 vs 45 ms "Okay."; 73 vs 73 ms long); correlation with fp32 is 0.96–0.99. **Not adopted.**
- **Hardware-accelerated GPU scheduling:** `HwSchMode` not set = Windows 11 default (normally on). Comparing on vs off needs a reboot: left to the user.
- **CUDA graphs / torch.compile:** not tried. Kokoro's inputs change length every clause, and `torch.compile` needs Triton, which has no official Windows build. Stays optional R&D.
- **The LLM header timeout (2 s) + one retry** is in place. No stall happened in these 72 turns.
- **Bug found by this test:** VAD positions restart at every resume, but the stream counter didn't, so speech-end times drifted by the whole answer length from turn 2 on (e.g. "STT 14 s"). Fixed (count in VAD coordinates), with a regression test.

### R0 + C1 + B1 results (2026-09-30)

| Step | Metric | Target | Measured |
|---|---|---|---|
| C1 | Identity questions answered as Nexa | all | ✅ 8/8 (never "Qwen" / "Alibaba") |
| B1 | Speech end → first audio p50, 20 synthetic turns (BEFORE = old prompt + 6-word first phrase) | better | ✅ **1083 → 1026 ms** (−5%). TTS first audio 309 → 247 ms |
| B1 | Same, p95 | — | 1123 → 1278 ms: one LLM first-token outlier (p95 66 → 294 ms), which B1 doesn't touch. Re-check in the next checkpoint |
| R0 | Page file | fixed | C:\pagefile.sys 16–32 GB (was system-managed 6.7 GB); **effective after a restart** |
| R0 | Voice LLM cold load | ≈ 9 s | ✅ **2.5 s** from C:\Ollama\Models (was 30.2 s from the D: HDD); big models linked to D: |
| R0 | Low memory | clear message | ✅ benches stop with "Low memory: only 5.7 GB of 38.2 GB..." instead of crashing |

### B2 + A4 results: speculation + Smart Turn (2026-09-30)

20 normal turns + 24 turns with an 800 ms pause inserted mid-sentence (at a word boundary), synthetic voice, speculation on, Smart Turn threshold 0.5.

| Join window | M1 p50 / p95 (normal) | Pause test p50 | Reopen rate (normal / pause) | Cut-offs normal | Cut-offs 800 ms pause (M4) |
|---|---|---|---|---|---|
| before (no speculation, 700 ms) | 1026 / 1278 | — | — | — | — |
| 700 ms | 726 / 952 | 720 | 5% / 31% | 0 of 20* | ❌ 8 of 24 (33%) |
| **500 ms (chosen)** | **655 / 822** | 610 | 5% / 31% | 0 of 20* | ❌ 8 of 24 (33%) |
| 400 ms | 639 / 944 | (stopped after 10 turns) | 5% / — | 0 of 20* | — |

\* The metric showed 1 of 20 because "three point five" was transcribed as "3.5" (a false alarm). The counter normalises now.

- **Speculation works:** 20/20 answers were prepared before the commit; audio is held until commit (test-guarded).
- **GPU nudge at speech end** competed with speculation (TTS first audio 505 ms). The nudge now happens only at speech start: TTS first audio during speculation is **237–249 ms p50** (same as without speculation, 247 ms).
- **p95 outliers explained:** every LLM first token > 200 ms was a **prompt-cache miss** (833–1663 tokens re-evaluated, 175–236 ms), sometimes with a cold GPU (last nudge 2.5–3.2 s earlier). No Ollama queueing, no contention.
- **M4 fails:** when a mid-sentence pause is longer than the join window, Smart Turn called 8 of 24 unfinished sentences complete ("Fix the first", "Show me the last", "How many files?"). The join window can't fix this; better end-of-turn signals can.

### Cut-off fix + prompt cache (2026-10-01)

| Run | M1 p50 / p95 | Cut-offs (M4) | Prompt cache hits | LLM first token > 200 ms |
|---|---|---|---|---|
| Before (B2 + A4, threshold 0.5) | 655 / 822 | normal 0/20 · 800 ms pause **8/24 (33%)** | (mis-measured) | 3 |
| Threshold 0.8 + text signal | 663 / 918 | normal 0/20 | 20/20 | 5 (cold GPU) |
| + GPU kept warm during long sentences | **612 / 725** | normal **0/20** · 800 ms pause **4/24 (17%)** · 500 ms pause **4/24 (17%)** | 20/20 · 24/24 · 24/24 | **0** |

- **Text signal** (`pipeline/turn_text.py`): a dangling last word (the / to / my / and / first / last…) or a trailing comma = unfinished (strong). Missing end punctuation only matters if Smart Turn is < 0.95 sure (weak hint).
- **Threshold:** offline, 0.5–0.8 give the same cut-offs; 0.9 made a normal sentence wait ("Stop the task." scored 0.81). **0.8 chosen.**
- **Remaining cut-offs:** all 4 are sentence starts that are complete sentences on their own ("How many files?", "Read the README file.", "Write a short note.", "The version should be 3.5."). No end-of-turn signal can know more words follow. They need barge-in continuation (B4: the user keeps talking, Nexa stops and merges the sentence).
- **The "prompt not cached" diagnosis from the previous checkpoint was wrong:** it read `prompt_eval_count` (the whole prompt) instead of the uncached part (`prompt_eval_count − prompt_eval_cached_count`). The real hit rate was ~100% all along; the slow first tokens were a **cold GPU** during long sentences. Fixed with a nudge every ~1.5 s while the user speaks.
- **Block trimming** (`agent/memory.py`): history is trimmed to 60% of the budget at once instead of one turn per request. 120-turn simulation: the prefix changes 6 times instead of every turn from turn 38 on (cache hit rate ~31% → 95% in long conversations).

### Step 2 results: first saved scorecard (2026-10-01, new prompt + normaliser)

| Metric | Now | Target |
|---|---|---|
| M1 turn latency p50 / p95 | 630 / 714 ms | < 500 / < 800 ms |
| M4 cut-offs (800 ms mid-sentence pause) | 17% (4/24, all complete sentence starts: needs B4) | < 2% |
| M8 answer quality (50 questions) | 66%: advice 90, general 86, **iak 12**, identity 100, reasoning 100, trap 100 | > 85% |
| M9 hallucination | 2% (1/50: "Lab Pe Aati Hai Dua" attributed to Gulzar) | < 2% |
| Speakable style | 100% | — |
| Prompt cache / slow first tokens | 100% / 0 | — |

- Idara Al Khair questions fail because the model doesn't know them, and it correctly says "I don't know" instead of inventing (the 2 unanswerable ones pass). RAG (step 7) should fix this.
- **Judge caveat:** qwen3:14b accepted "seventeen times six is one hundred and twenty" (wrong: 102) as correct. Math answers need an exact check, not an LLM judge.

### Section 1 results: turn-taking (entity mode + fixes, 2026-10-02, commits b029503 + db0f785)

| Metric | Before | Now |
|---|---|---|
| Entity cut-offs (24 dictated numbers / emails / addresses / spellings) | 50% | **0%** |
| Entity turn latency p50 / p95 | 1216 / 2526 ms (2.5 s max wait) | **906 / 1823 ms** (1.8 s max wait) |
| "Stop the task." | 1626 ms (Smart Turn 0.37, held to the cap) | **721 ms** |
| Cut-offs, 800 ms mid-sentence pause | 25% (timing-based count) | **8%** (2/24) |
| Normal 20 turns M1 p50 / p95 | 630 / 714 ms | **669 / 721 ms** (+6%, within 10%), 0 cut-offs |

- **Entity mode** (`pipeline/entity.py`): dictation is recognised from the transcript's shape (digit runs, "at … dot", single letters, address nouns + numbers, a field being given) or from Nexa having asked for one. It waits 1.2 s, or 1.8 s right after a digit group / letter, and commits at normal speed once the entity looks complete (11-digit phone / +92, 13-digit CNIC, 4-digit PIN, 6-digit OTP, email with a known domain ending).
- **Short commands:** stop / cancel / pause / never mind always commit at once; short complete sentences (≤ 4 words, end punctuation) accept Smart Turn ≥ 0.2.
- **Decoder confidence:** Parakeet token logprobs. Measured: the final "." of 20 full sentences was always ≥ −0.02; on 60 cut clips it was mostly −0.1 to −0.8. An unsure end ("." < −0.15, or the last word < −0.3 without punctuation) counts as unfinished. Cost: 2 complete sentences in the pause test waited 1.3–1.4 s.
- **Remaining pause cut-offs** ("Run all the unit", "Delete the temporary file.") end on words the decoder is sure of: they need barge-in continuation.
- **num_ctx stays 4096:** 8192 fits (+0.7 GB VRAM) and cut cache rebuilds from 3 to 1 in 120 turns, but that one rebuild cost 1.5 s and p50 was ~3% slower.

### Section 2 results: echo cancellation + barge-in (2026-10-03, plan 1b steps 3 + 4)

**What was built:** `voice/aec.py` (WebRTC APM AEC3 via LiveKit, 10 ms frames, the player's exact output as the reverse stream, stream delay measured online by GCC-PHAT, warm-up tracking) in the local audio layer; `pipeline/bargein.py` (backchannel / false alarm / echo / real interruption, protected clauses); Player pause / resume / protected chunks; the orchestrator keeps listening while Nexa speaks (non-blocking answers). Memory keeps only the clauses the user heard to the end; talked over before 0.3 s of audio = the next words continue the turn.

**Bench** (`bench/bargein_test.py`, no mic was connected, so a simulated room drives the real pipeline in real time): laptop speakers = 20 + 20 ms latency, 180 ms reverb, speaker distortion, echo **+3 dB louder than the user** (hard case); laptop-low = echo −3 dB; Bluetooth earbuds = 150 ms output latency, echo −29 dB.

| | laptop (+3 dB echo) | laptop-low (−3 dB) | earbuds |
|---|---|---|---|
| Interruptions stopped | 19/20 | 19/20 | 10/10 |
| **Stop time M5** (VAD speech start → speaker silent, incl. output latency) | p50 94, max 116 ms | p50 94, max 116 ms | p50 246, max 261 ms (150 ms of it is the earbuds' own buffer) |
| Stop time from the very first sound of the voice | p50 328 ms | p50 232 ms | p50 297 ms |
| Follow-up answer correct | 16/20 | 19/20 | 10/10 |
| Memory = only what was heard | 20/20 | 19/20 | 10/10 |
| Self-interruptions while Nexa talks | **0 in 325 s** | 0 in 317 s | 0 in 140 s |
| Backchannels / coughs-clicks-knock: Nexa kept talking | 4/6 · 3/3 | 4/6 · 3/3 | 4/6 · 3/3 |
| Protected segment (account number) | plays to its end, then pauses | — | plays to its end |

- **Measured delays:** AEC delay estimate exact (40 / 120 / 200 ms in the simulation); VAD needs 79–113 ms (p50) after the first audible sample even with no echo, so "< 150 ms from the first sound" is not reachable with a VAD; M5 is measured from the VAD's speech start.
- **Failures on the hard laptop profile:** when Nexa's echo is louder than the user, AEC3's double-talk suppression can swallow a whole interruption (2/20: "No, I mean green tea", "What was the first tip again?"). At −3 dB echo it didn't happen. The other misses were STT/LLM errors ("capital of Japan" heard as "capital to pay", "2 plus -2 is 0").
- **Backchannel misses** are STT errors on synthetic hums: "Mm-hmm" → "Bam.", "Uh-huh" → "Yeah, I think."
- **Found and fixed by the bench:** memory fragments ("The internet began as...", "... —") made the model copy them after many interruptions → memory now keeps whole heard clauses only; a leaked "Okay" paused Nexa once at VAD threshold 0.4 → threshold 0.5 while Nexa's own voice is loud.
- **Regression:** normal 20 turns M1 p50 / p95 **679 / 735 ms** (was 669 / 721: +1.5%), 0 cut-offs.
