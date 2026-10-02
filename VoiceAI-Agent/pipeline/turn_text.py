"""Text signals for "has the user finished?", combined with Smart Turn (plan step A4 fix).

Strong signal: the transcript ends on a word a sentence can't end on ("Fix the first",
"Show me the last", "I want to"), or on a comma. Then the turn is unfinished, whatever Smart Turn
says. Weak hint: no end punctuation (. ! ?). Parakeet often leaves out "?" on short questions, so
it only makes Nexa a bit stricter about Smart Turn's confidence, it never decides on its own.

Decoder confidence (Parakeet token log-probabilities): when the end punctuation or the last word
is unsure, the audio was most likely cut mid-word or mid-sentence ("Stop the t", "Open my pro"),
so the turn is unfinished. Short commands are the other way round: "Stop." / "Cancel that." always
commit at once, and a short complete sentence ("Stop the task.") needs less from Smart Turn,
which scores short utterances low (0.37 for "Stop the task." on 2026-10-01).
"""

from __future__ import annotations

import re

DANGLING = {
    # articles, possessives, determiners
    "a", "an", "the", "my", "your", "our", "their", "his", "her", "its", "every", "each",
    # prepositions
    "to", "of", "for", "with", "in", "on", "at", "from", "by", "about", "into", "onto", "than",
    "like", "between", "through", "without", "under", "over",
    # conjunctions
    "and", "or", "but", "because", "if", "although", "unless", "while",
    # words that announce what comes next
    "first", "last", "next", "very", "more", "most", "some", "any",
}
END_PUNCTUATION = (".", "!", "?", "…")
# Commands that must always be fast (first word, short utterance)
COMMANDS = {"stop", "cancel", "pause", "quit", "exit", "enough", "halt"}
COMMAND_PHRASES = ("never mind", "nevermind", "shut up", "be quiet")
SHORT_WORDS = 4  # "short sentence" = at most this many words
SHORT_FLOOR = 0.2  # Smart Turn score enough for a short complete sentence
UNSURE_PUNCTUATION = -0.15  # end punctuation token below this = probably cut (log-probability)
UNSURE_WORD = -0.3  # ... the last word, when there is no end punctuation


def _last_word(text: str) -> str:
    words = re.findall(r"[A-Za-z']+", text)
    return words[-1].lower() if words else ""


def dangling(text: str) -> bool:
    """Strong signal: the sentence can't end here."""
    stripped = text.rstrip().rstrip("\"')]}»”’")
    if not stripped:
        return False
    if stripped.endswith((",", ";", ":", "-", "–")):
        return True
    if stripped.endswith(END_PUNCTUATION) and _last_word(stripped) not in DANGLING:
        return False
    return _last_word(stripped) in DANGLING


def missing_end_punctuation(text: str) -> bool:
    """Weak hint only (Parakeet often omits '?' on short questions)."""
    stripped = text.rstrip().rstrip("\"')]}»”’")
    return bool(stripped) and not stripped.endswith(END_PUNCTUATION)


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def is_command(text: str) -> bool:
    """A short stop/cancel-style command ("Stop.", "Cancel that.", "Never mind.")."""
    words = _words(text)
    if not words or len(words) > SHORT_WORDS:
        return False
    return words[0] in COMMANDS or " ".join(words).startswith(COMMAND_PHRASES)


def unsure_end(text: str, end_logprob: float | None) -> bool:
    """The decoder wasn't sure about the end: the audio was probably cut."""
    if end_logprob is None:
        return False
    limit = UNSURE_WORD if missing_end_punctuation(text) else UNSURE_PUNCTUATION
    return end_logprob < limit


def turn_complete(text: str, smart_turn: tuple[bool, float] | None, weak_floor: float = 0.95,
                  end_logprob: float | None = None) -> tuple[bool | None, str]:
    """Combine Smart Turn's verdict with the text. Returns (complete, reason).

    smart_turn: (complete, probability) from Smart Turn, or None if it isn't used. Without
    Smart Turn only the text signals can mark a turn unfinished. end_logprob: the decoder's
    confidence in the end of the transcript (voice.stt.end_confidence), or None.
    """
    if dangling(text):
        return False, f"ends on '{_last_word(text) or text.rstrip()[-1:]}'"
    if is_command(text):
        return True, "short command"
    if unsure_end(text, end_logprob):
        return False, f"unsure last word ({end_logprob:.2f})"
    if smart_turn is None:
        return None, "no smart turn"
    complete, probability = smart_turn
    short = len(_words(text)) <= SHORT_WORDS and not missing_end_punctuation(text)
    if not complete and short and probability >= SHORT_FLOOR:
        return True, f"short sentence, smart turn {probability:.2f}"
    if not complete:
        return False, f"smart turn {probability:.2f}"
    if missing_end_punctuation(text) and probability < weak_floor:
        return False, f"no end punctuation and smart turn only {probability:.2f}"
    return True, f"smart turn {probability:.2f}"
