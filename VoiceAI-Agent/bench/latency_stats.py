"""Latency distribution, outlier explanations and cut-off checks for the conversation benches."""

from __future__ import annotations

import re

import numpy as np

STAGES = (("STT final", "speech_end", "stt_final"), ("join wait", "stt_final", "turn_commit"),
          ("LLM 1st token", "turn_commit", "llm_first_token"), ("TTS 1st audio", "llm_first_token", "tts_first_audio"),
          ("queue->play", "tts_first_audio", "playback_start"))
POINTS = (("min", 0), ("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99), ("max", 100))
DIGITS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
          "six": "6", "seven": "7", "eight": "8", "nine": "9"}


def distribution(values: list[float]) -> dict[str, float]:
    """min / p50 / p90 / p95 / p99 / max (ms). p99 needs ~100 values to mean anything."""
    if not values:
        return {}
    return {name: float(np.percentile(values, q)) for name, q in POINTS}


def format_distribution(dist: dict[str, float]) -> str:
    return "  ".join(f"{name} {dist[name]:.0f}" for name, _ in POINTS if name in dist) + " ms"


def explain(turn, medians: dict[str, float]) -> str:
    """Why this turn was slow: the stage furthest above its median, with its cause."""
    excess = []
    early = (turn.ms("turn_commit", "tts_first_audio") or 0) < 0  # answer audio was ready before the commit
    for name, a, b in STAGES:
        value = turn.ms(a, b)
        if early and name in ("LLM 1st token", "TTS 1st audio"):
            continue  # prepared during the pause: not on the path the user waited for
        if early and name == "queue->play":
            value = turn.ms("turn_commit", "playback_start")  # only the wait after the commit counts
        if value is not None and name in medians:
            excess.append((value - medians[name], name, value))
    if not excess:
        return "no stage data"
    extra, name, value = max(excess)
    reason = getattr(turn, "commit_reason", "")
    if reason.startswith("entity mode") and name in ("join wait", "queue->play"):
        # held on purpose for a number / email / spelling: not a speed problem
        wait = turn.ms("speech_end", "turn_commit")
        return f"entity wait {wait:.0f} ms by design: {reason}" if wait is not None else f"entity wait: {reason}"
    cause = f"{name} {value:.0f} ms (+{extra:.0f} over its median)"
    if name == "join wait" and reason:
        cause += f": {turn.commit_reason}"
    elif name == "LLM 1st token" and getattr(turn, "slow_cause", ""):
        cause += f": {turn.slow_cause}"
    elif name == "STT final":
        cause += ": final decode of a long utterance"
    elif name in ("TTS 1st audio", "queue->play"):
        cause += ": voice synthesis / GPU contention"
    return cause


def compact(text: str) -> str:
    """Lowercase letters and digits only, digit words as digits: 'zero three' == '03' == '0 3'."""
    out, repeat = [], 1
    for token in re.findall(r"[a-z]+|\d+", text.lower()):
        if token in ("double", "triple"):
            repeat = 2 if token == "double" else 3
            continue
        out.append(DIGITS.get(token, token) * repeat)
        repeat = 1
    return "".join(out)


def is_cut_off(said: str, heard: str, final_key: str | None, normalize, reference: str | None = None) -> bool:
    """With a final_key (entity bench): the committed text must contain the last group.
    `reference` is a one-shot decode of the whole recording: when even that misses the final
    key, it's a recognition error, not a cut-off, so the reference's last three words are the key.
    Without: fewer than 70% of the words of what was said."""
    if final_key:
        key = compact(final_key)
        if reference is not None and key not in compact(reference):
            words = re.findall(r"[a-z]+|\d+", reference.lower())
            key = compact(" ".join(words[-3:])) if words else key
        return key not in compact(heard)
    return len(normalize(heard).split()) < 0.7 * len(normalize(said).split())
