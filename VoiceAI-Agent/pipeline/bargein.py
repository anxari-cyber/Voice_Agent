"""Barge-in decisions (plan 1b step 4): is the user really interrupting?

When the user starts speaking while Nexa talks, the speaker is paused at once (Player.pause,
< 150 ms) but the answer is kept. Then:
- the speech goes on longer than `backchannel_max` -> a real interruption: the LLM and TTS are
  cancelled and only what the user heard stays in memory;
- it was short -> `classify` looks at the transcript: a backchannel ("yeah", "okay", "mm-hmm"),
  a false alarm (a cough, a click: no words) or Nexa's own voice (echo the canceller missed)
  -> resume where it paused; anything else ("No.", "Stop.", "Wait") -> interrupt.

Protected segments (`is_protected`): a clause with bank details, a phone number, an IBAN or an
email is played to the end even if the user talks over it (Player protected chunks).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from pipeline.entity import _digit_runs, _tokens
from pipeline.turn_filter import ignore_reason, words
from pipeline.turn_text import is_command

BACKCHANNELS = {
    "yeah", "yes", "yep", "yup", "ok", "okay", "right", "sure", "alright", "mm-hmm", "mhm", "mmhmm",
    "uh-huh", "hmm", "hm", "mm", "mmm", "aha", "ah", "oh", "cool", "nice", "great", "got", "it", "i",
    "see", "uh", "huh",
}
BACKCHANNEL_PHRASES = {"got it", "i see", "uh huh", "mm hmm", "all right", "oh okay", "okay okay", "yeah yeah"}
ECHO_SIMILARITY = 0.6  # transcript this close to Nexa's recent words = its own voice
PROTECTED_WORDS = {"account", "iban", "card", "routing", "swift", "sort", "cnic", "phone", "number", "pin"}
EMAIL = re.compile(r"\S+@\S+\.\w+|\b\w+\s+at\s+\w+(\s+dot\s+\w+)+\b", re.IGNORECASE)
IBAN = re.compile(r"\b[A-Z]{2}\d{2}\s?[A-Z0-9]{4}", re.IGNORECASE)


def is_backchannel(text: str) -> bool:
    """Only acknowledgement words ("yeah", "okay", "mm-hmm", "got it")."""
    found = words(text)
    if not found or len(found) > 3:
        return False
    joined = " ".join(w.replace("-", " ") for w in found)
    return joined in BACKCHANNEL_PHRASES or all(w in BACKCHANNELS for w in found)


def echo_similarity(text: str, agent_text: str) -> float:
    """How closely the transcript matches some stretch of what Nexa just said (0..1)."""
    heard, said = words(text), words(agent_text)
    if not heard or not said:
        return 0.0
    size = len(heard)
    best = 0.0
    for start in range(max(1, len(said) - size + 1)):
        window = said[start : start + size + 1]
        best = max(best, SequenceMatcher(None, heard, window).ratio())
    return best


def classify(text: str, speech_s: float, agent_text: str = "", min_speech_s: float = 0.35,
             backchannel_max_s: float = 0.5) -> tuple[str, str]:
    """("resume" | "interrupt", reason) for a short utterance heard while Nexa was talking."""
    if text.strip() and len(words(text)) >= 2 and echo_similarity(text, agent_text) >= ECHO_SIMILARITY:
        return "resume", "echo"
    if is_command(text):
        return "interrupt", "command"
    if is_backchannel(text) and speech_s <= backchannel_max_s + 0.3:  # the VAD adds ~0.1-0.3 s
        return "resume", "backchannel"
    # A cough or a click gives no words (or only filler sounds). A short real word ("No.",
    # "Wait.", or "Actually" before a pause) is an interruption, however short the segment.
    reason = ignore_reason(text, max(speech_s, min_speech_s), min_speech_s)
    if reason:
        return "resume", f"false alarm ({reason})"
    return "interrupt", "speech"


def is_protected(text: str) -> bool:
    """A clause that must not be cut: bank / card / phone numbers, an IBAN, an email address."""
    low = {t.lower() for t in _tokens(text)}
    runs = _digit_runs(_tokens(text))
    if runs and max(runs) >= 5:
        return True
    if runs and max(runs) >= 3 and low & PROTECTED_WORDS:
        return True
    return bool(EMAIL.search(text) or IBAN.search(text))


@dataclass
class BargeInStats:
    """Counters for the scorecard (M5 stop latency, M6 false interruptions, echo metric)."""

    pauses: int = 0  # the speaker was paused because the user (or something) spoke
    interrupts: int = 0  # real interruptions (answer cancelled)
    resumes: dict[str, int] = field(default_factory=dict)  # resumed, by reason
    echo_hits: int = 0  # transcript matched Nexa's own recent words
    early: int = 0  # paused < early_ms after Nexa started speaking (a typical echo symptom)
    deferred: int = 0  # the pause waited for a protected segment
    stop_ms: list[float] = field(default_factory=list)  # speech start -> speaker silent

    def resumed(self, reason: str) -> None:
        key = reason.split(" (")[0]
        self.resumes[key] = self.resumes.get(key, 0) + 1
        if key == "echo":
            self.echo_hits += 1

    def summary(self) -> dict:
        return {"pauses": self.pauses, "interrupts": self.interrupts, "resumes": dict(self.resumes),
                "echo_hits": self.echo_hits, "early_pauses": self.early, "deferred": self.deferred,
                "stop_ms": [round(v) for v in self.stop_ms]}
