# Nexa UI protocol

The engine and the window talk over one local WebSocket: `ws://127.0.0.1:<port>/ws?token=<token>`.
The port is random and the token is new every launch. Both are in the window's URL, and the
server only listens on 127.0.0.1. Every message is one JSON object.

## Engine → window

| `type` | Fields | Meaning |
|---|---|---|
| `snapshot` | `phase, state, steps, devices, history, settings, muted, error` | Sent first on every connect: the full current picture |
| `phase` | `phase` (`loading` / `ready` / `error`), `error`, `startup_s` | Startup progress as a whole |
| `step` | `step`, `label`, `status` (`waiting` / `active` / `done` / `error`), `detail` | One loading step |
| `state` | `state` (`listening` / `thinking` / `speaking`) | The conversation state |
| `level` | `mic` (0–1) | Mic level, about 16 per second |
| `devices` | `mic`, `speaker` (labels, empty = none) | The devices in use changed |
| `user_partial` / `user_final` | `text` | Live words while you talk / your final sentence |
| `agent_start` / `agent_delta` | `text` | The answer starts / the next streamed piece |
| `turn` | `user, agent, interrupted, error, spoken_s, latency{heard, stt, wait, llm, tts}` | A finished turn (ms) |
| `ignored` | `text`, `reason` | A turn that was noise / only filler sounds |
| `notice` | `text`, `level` | Device changes and other information |
| `muted` / `cleared` / `settings` | `muted` / – / `settings`, `voices`, `limits` | Results of commands |
| `heard` | `text`, `unsure` (words) | Listen test: what speech recognition heard (no answer follows) |
| `vocabulary` | `terms`, `file` | The custom vocabulary (Settings → Words Nexa should know) |

## Window → engine

| `cmd` | Fields | Effect |
|---|---|---|
| `interrupt` | – | Stop the current answer (LLM, TTS and playback) |
| `mute` | `muted` (bool) | Ignore the microphone, or listen again |
| `new_chat` | – | Forget the conversation |
| `settings` | `settings{voice, speed, silence_ms, theme, save_utterances, listen_test}` | Apply and save settings (values are clamped) |
| `vocabulary` | `terms` (one per line) | Save the custom vocabulary (new lines = your terms; deleted ones stay removed) |
