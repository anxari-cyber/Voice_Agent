# Nexa Strength Audit: Where It's Weak and How to Make It Strong

> **For Claude Code:** this is an audit plus research notes, not a new plan. Verify each point
> against the code and the latest measurements, correct anything that is wrong, then fold the
> accepted items into `plan_v3_roadmap.md` (section 1b order). Keep the checkpoint process.
> Research items marked **(verify)** must be checked (licence, VRAM, real latency on the
> RTX 5050) before they are adopted.

**Goal:** a professional, highly intelligent, fully local voice agent. It is not a copy of any
product. It should work with any mic and speaker, understand accurately, answer fast and
correctly, handle interruptions naturally, and be usable from anywhere.

**Hardware limits:** RTX 5050 8 GB VRAM, Ryzen 5 7500F, 32 GB RAM, Windows 11.

---

## 1. Scorecard: how we'll judge "strong"

Every weakness below maps to one of these numbers. They are measured in every checkpoint (the
regression check already agreed).

| # | Metric | What it means | Nexa now | Target | Industry reference |
|---|---|---|---|---|---|
| M1 | **Turn latency p50 / p95** | You stop talking → first sound of the real answer | 1.07 s / ~1.12 s | **< 0.5 s / < 0.8 s** | p95 < 800 ms is "good"; many production agents have a median of 1.4–1.7 s |
| M2 | **Perceived latency p50** | You stop talking → first sound (filler or answer) | same as M1 | **~0.25–0.3 s** | — |
| M3 | **WER, your voice, decent mic** | Word error rate on the 30 recorded commands | not measured on your voice | **< 5%** (< 8% minimum) | < 5% enterprise, 5–10% acceptable |
| M4 | **Cut-off rate** | Nexa answers before you finished | not measured | **< 2%** of turns | — |
| M5 | **Barge-in stop time** | You start talking → Nexa's audio stops | no barge-in yet | **< 150 ms** | — |
| M6 | **False interruption rate** | Nexa stops for its own voice, a cough or noise | — | **0** in 5 min on speakers | — |
| M7 | **Barge-in recovery** | After an interruption, the reply is correct and in context | — | **> 90%** | > 90% |
| M8 | **Answer quality** | Correct, relevant answers on a fixed 50-question set (judged) | not measured | **> 85%** correct | task success > 85% |
| M9 | **Hallucination rate** | Made-up facts on the same set | not measured | **< 2%** | < 1% |
| M10 | **Voice naturalness (MOS)** | Your 1–5 rating | not rated | **≥ 4.0** | 3.8–4.3 good, 4.3+ excellent |
| M11 | **Robustness** | Hours of use without a crash, device loss, out-of-memory | failed on mic/memory | **2 h soak test, 0 crashes** | — |

**New benches needed:** a cut-off test (M4), a false-interruption test on speakers (M6), an
interruption-recovery set (M7; ideas from IHBench), and a 50-question quality/hallucination set
(M8/M9, judged by a script plus your spot checks).

---

## 2. Weakness audit by layer

Severity: 🔴 blocks the goal · 🟠 hurts quality clearly · 🟡 polish

### 2.1 Audio front-end (the mic side)

| Weakness | Severity | Fix |
|---|---|---|
| **No echo cancellation (AEC).** Without headphones Nexa hears itself, so barge-in on speakers is impossible | 🔴 | **Browser front-end** (Chrome WebRTC AEC3 via `getUserMedia({echoCancellation, noiseSuppression, autoGainControl})`) **and** native desktop AEC with the **WebRTC APM** (e.g. LiveKit `AudioProcessingModule`: AEC, noise suppression, AGC, high-pass; 10 ms frames; speaker audio fed as the reverse stream) **(verify)** |
| No noise suppression or auto-gain before STT | 🟠 | The same APM or browser processing. DeepFilterNet only if it measurably beats APM (numpy<2 conflict) |
| Device picking was fragile (a WDM-KS entry was chosen, and it crashed when the device slept) | 🔴 | Automatic picking that follows the Windows default, WASAPI→MME→DirectSound, a probe before use, hot-plug (already requested) |
| Bluetooth hands-free = phone-quality audio | 🟠 | Detect it and tell the user (A6). Make the browser path work with any mic |
| Mic level not monitored | 🟡 | A level meter plus "mic too quiet / clipping" warnings in the UI |

### 2.2 Turn-taking (knowing when to speak and when to stop)

| Weakness | Severity | Fix |
|---|---|---|
| Fixed 500–700 ms "are you done?" wait, the biggest latency cost | 🔴 | B2 speculative start + A4 Smart Turn v3.2 (already downloaded) |
| No barge-in | 🔴 | B4: stop audio, cancel the LLM and TTS, and truncate memory to what was heard (the parts exist) |
| Sentences split at pauses → fragments answered | 🟠 | Smart Turn, plus reopen logic |
| Backchannels ("mm-hmm", "okay") would count as interruptions | 🟠 | Short-backchannel filter: confirm with STT words before stopping for good |
| No handling of silence ("Are you still there?") or a clean end of conversation | 🟡 | Idle timer and polite close; optional wake word (openWakeWord) or push-to-talk mode **(verify licence)** |

### 2.3 Speech recognition (accuracy)

| Weakness | Severity | Fix |
|---|---|---|
| **Never measured on your real voice** | 🔴 | A1 recordings (AirPods baseline now, decent mic later) |
| Parakeet v2 int8 only: English only, some accuracy lost to compression | 🟠 | A2 bake-off: Parakeet v2 fp32, Parakeet v3 (more noise-robust), Whisper large-v3-turbo, **Qwen3-ASR-0.6B** (Apache-2.0, multilingual; check that Urdu/Hindi are covered and measure latency) **(verify)**. Canary-Qwen and Voxtral Realtime are too big for 8 GB next to the LLM |
| No confidence → wrong words get answered confidently | 🟠 | A5: token `logprobs` from onnx-asr → "Sorry, could you repeat that?" with a cap |
| No custom vocabulary (Nexa, Idara Al Khair, names, technical terms) | 🟠 | A hot-word list: LLM-side correction prompt plus a phonetic fix-up table. Whisper `initial_prompt` if Whisper is chosen |
| English only | 🟡 (🟠 if Urdu is needed) | Per-session language: Whisper-turbo or Qwen3-ASR for Urdu/Hindi |

### 2.4 Brain (intelligence)

| Weakness | Severity | Fix |
|---|---|---|
| **No tools**: can't check the time, calculate, take notes, read files or search | 🔴 for "intelligent" | C3: tool calling (Qwen3 supports it in Ollama), a skills registry, permission levels, voice confirmation for risky actions |
| **No long-term memory** (forgets you between sessions) | 🟠 | C4: a local memory store, injected after the cached system prompt |
| **No knowledge grounding** → hallucination risk, can't answer from your organisation's documents | 🟠 | RAG as a tool: local embeddings (e.g. bge-m3 or nomic-embed via Ollama, on CPU) + a local vector store. Answer "I don't know" when retrieval finds nothing |
| Small 4B model: fast but limited reasoning | 🟠 | C2: bake-off (Qwen3-4B vs 8B/9B-class vs Gemma-class) on the M8/M9 set. **Router:** the 4B answers instantly, and hard questions go to the bigger model with a filler ("Let me think about that…"). Rule: M1 must not get worse on normal turns |
| No awareness of time, date or context | 🟡 | Put a small dynamic context block (time, date, UI state) in the user turn, never in the system prompt |
| No self-check for spoken answers (numbers, safety) | 🟡 | The speakable-text normaliser (2.3 in plan v3) plus a short "don't guess facts" rule, measured by M9 |

### 2.5 Voice output (TTS)

| Weakness | Severity | Fix |
|---|---|---|
| **GPU contention**: Kokoro's first audio goes from ~50 ms to ~180–300 ms while the LLM runs | 🟠 | A 2–3 word first phrase (B1 done), speculation hides it (B2), fillers pre-synthesised. Test the CUDA stream priority and a separate TTS process. Optional hardware: a small second GPU for TTS |
| Limited expressiveness (flat emotion) | 🟡 | Kokoro stays primary (fastest, Apache-2.0). Evaluate **Chatterbox** (MIT, expressive, voice cloning) only as an optional "quality mode"; it needs 4–6 GB, so it probably won't fit next to the LLM **(verify)**. Orpheus 3B is too big. F5-TTS is non-commercial |
| Names and terms mispronounced | 🟡 | A pronunciation lexicon (a custom G2P override list) |
| No Urdu voice | 🟡 | Kokoro Hindi voices for spoken Urdu, and per-session voice selection |

### 2.6 Reach ("usable everywhere")

| Weakness | Severity | Fix |
|---|---|---|
| Desktop only; no API | 🔴 for the goal | Phase D: a Realtime-style WebSocket/WebRTC server + browser client (which also gives AEC for free) + an embeddable widget |
| One conversation at a time | 🟡 | Sessions with shared models, and `max_sessions` |
| No auth | 🔴 before any network exposure | API keys, localhost by default, rate limits |

### 2.7 Reliability and operations

| Weakness | Severity | Fix |
|---|---|---|
| Memory pressure (33.6 of 36.7 GB committed), small page file, extra Ollama models loaded | 🟠 | A system-managed page file. At startup, check `ollama ps` and warn or unload other models. Benches reuse the running models |
| Slow startup (20–40 s) | 🟡 | Load in parallel (partly done), keep Ollama warm, and a "warming up…" state in the UI |
| No watchdog | 🟠 | Auto-restart of failed components (mic lost, Ollama down, TTS crash), with a spoken or UI message instead of a crash |
| No soak test | 🟠 | A 2-hour scripted soak (M11) |

### 2.8 Privacy and trust (strength for an NGO)

- ✅ Already local and offline.
- Keep utterance logging **off** by default, with a visible indicator when it's on.
- Add a clear "delete my data" action (memory and recordings).
- Keep every third-party model licence in `THIRD_PARTY_NOTICES.md`. Watch the non-commercial ones (OmniVoice, F5-TTS, MMS-TTS).

---

## 3. Top upgrades ranked by impact

| Rank | Upgrade | Fixes | Metrics |
|---|---|---|---|
| 1 | **B2 speculation + A4 Smart Turn** | The biggest latency cost and cut sentences | M1, M4 |
| 2 | **Echo cancellation (browser + APM)** | Speakers and any mic, safe barge-in | M5, M6 |
| 3 | **B4 barge-in + context repair + backchannel filter** | Natural conversation | M5–M7 |
| 4 | **A1/A2 real-voice STT bake-off + A5 confidence + hot-words** | Wrong words | M3 |
| 5 | **Tools (C3) + RAG + memory (C4)** | "Intelligent": can actually do and know things | M8, M9 |
| 6 | **Brain router (C2)** | Harder questions answered well without slowing normal turns | M8, M1 |
| 7 | **Browser client + server (Phase D)** | Use from anywhere | — |
| 8 | **Fillers with guard rails** | Feels instant | M2 |
| 9 | **Watchdog + soak test + memory hygiene** | Professional reliability | M11 |
| 10 | **Expressive voice / pronunciation lexicon / Urdu** | Polish and reach | M10 |

---

## 4. Suggested order (merge into plan section 1b)

1. **B2 + A4**: speculation + Smart Turn *(next, already approved)*
2. **Echo cancellation**: browser front-end first (it becomes the Phase D client), then desktop APM
3. **B4**: barge-in + backchannel filter, tested on laptop speakers without headphones
4. **A1 → A2 → A5 + hot-words**: accuracy, as soon as the decent mic arrives (AirPods baseline now)
5. **Fillers** (with the agreed guard rails)
6. **C3 tools → RAG → C4 memory**
7. **C2 brain router**
8. **Phase D server hardening**: sessions, auth, widget
9. **Watchdog + 2 h soak test**
10. **Polish**: expressive voice option, pronunciation lexicon, Urdu mode

Each step: code → tests → the full scorecard (section 1) compared with the previous step → Checkpoint report.

---

## 5. Research sources

- LiveKit WebRTC AudioProcessingModule (AEC, NS, AGC): https://docs.livekit.io/reference/python/livekit/rtc/apm.html
- LiveKit noise and echo cancellation: https://docs.livekit.io/transport/media/noise-cancellation/
- Echo cancellation in WebRTC (how browsers do it): https://www.protoface.com/blog/how-does-echo-cancellation-work-in-webrtc-for-livekit-and-browser-based-ai-avatars
- Pipecat local voice agents (local WebRTC, Smart Turn, Kokoro): https://github.com/kwindla/macos-local-voice-agents
- Pipecat speech input and turn detection: https://docs.pipecat.ai/pipecat/learn/speech-input
- Open ASR Leaderboard: https://huggingface.co/spaces/hf-audio/open_asr_leaderboard
- Best open ASR models 2026 (WER, languages, licence): https://www.marktechpost.com/2026/07/23/best-open-speech-recognition-asr-models-in-2026-wer-languages-latency-and-license-compared/
- Local TTS models tested (Kokoro, Chatterbox, Orpheus, F5): https://localaimaster.com/blog/best-local-tts-models
- Voice agent evaluation metrics and targets: https://hamming.ai/resources/voice-agent-evaluation-metrics-guide
- IHBench (post-interruption recovery): https://arxiv.org/html/2606.19595
- EVA-Bench (end-to-end voice agent evaluation): https://arxiv.org/html/2605.13841v3
- Benchmarking LLMs for voice agents (Daily): https://www.daily.co/blog/benchmarking-llms-for-voice-agent-use-cases/
