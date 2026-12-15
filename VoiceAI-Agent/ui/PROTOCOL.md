# Nexa UI protocol

The engine and the window talk over one local WebSocket: `ws://127.0.0.1:<port>/ws?token=<token>`.
The port is random and the token is new every launch. Both are in the window's URL, and the
server only listens on 127.0.0.1. Every message is one JSON object.

## Engine → window

| `type` | Fields | Meaning |
|---|---|---|
| `snapshot` | `phase, state, steps, devices, history, settings, muted, error, voice_id, enroll` | Sent first on every connect: the full current picture |
| `phase` | `phase` (`loading` / `ready` / `error`), `error`, `startup_s` | Startup progress as a whole |
| `step` | `step`, `label`, `status` (`waiting` / `active` / `done` / `error`), `detail` | One loading step. After the models: the startup checks `phone`, `earbuds`, `voice`, `myvoice` (app/startup_check.py; `myvoice` = Voice ID enrolment); while one is `active`, `detail` says what to do |
| `state` | `state` (`listening` / `thinking` / `speaking`) | The conversation state |
| `level` | `mic` (0–1) | Mic level, about 16 per second |
| `devices` | `mic`, `speaker` (labels, empty = none) | The devices in use changed |
| `user_partial` / `user_final` | `text` | Live words while you talk / your final sentence |
| `agent_start` / `agent_delta` | `text` | The answer starts / the next streamed piece |
| `turn` | `user, agent, interrupted, error, spoken_s, latency{heard, stt, wait, llm, tts}` | A finished turn (ms) |
| `ignored` | `text`, `reason` | A turn that was noise / only filler sounds / another person (`not your voice (0.12)`) |
| `notice` | `text`, `level` | Device changes and other information |
| `muted` / `cleared` / `settings` | `muted` / – / `settings`, `voices`, `limits` | Results of commands |
| `heard` | `text`, `unsure` (words) | Listen test: what speech recognition heard (no answer follows) |
| `vocabulary` | `terms`, `file` | The custom vocabulary (Settings → Words Nexa should know) |
| `voice_id` | `available`, `enrolled`, `created`, `seconds`, `threshold` | Voice ID ("Only my voice") status |
| `enroll` | `status` (`active` / `done` / `cancelled`), `sentence`, `index`, `total`, `progress` (0–1), `heard`, `note` | Record my voice: the sentence to read and how far it is |

## Window → engine

| `cmd` | Fields | Effect |
|---|---|---|
| `interrupt` | – | Stop the current answer (LLM, TTS and playback) |
| `skip_checks` | – | Stop waiting for the startup checks (phone mic, earbuds, "say something") and start |
| `mute` | `muted` (bool) | Ignore the microphone, or listen again |
| `new_chat` | – | Forget the conversation |
| `settings` | `settings{voice, speed, silence_ms, theme, save_utterances, listen_test, voice_id}` | Apply and save settings (values are clamped) |
| `vocabulary` | `terms` (one per line) | Save the custom vocabulary (new lines = your terms; deleted ones stay removed) |
| `enroll_voice` / `cancel_enroll` | – | Start / cancel Record my voice (Voice ID enrolment) |
| `forget_voice` | – | Delete the voice profile (Nexa answers anyone again) |
