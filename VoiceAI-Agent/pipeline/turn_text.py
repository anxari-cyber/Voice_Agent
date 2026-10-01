"""Text signals for "has the user finished?", combined with Smart Turn (plan step A4 fix).

Strong signal: the transcript ends on a word a sentence can't end on ("Fix the first",
"Show me the last", "I want to"), or on a comma. Then the turn is unfinished, whatever Smart Turn
says. Weak hint: no end punctuation (. ! ?). Parakeet often leaves out "?" on short questions, so
it only makes Nexa a bit stricter about Smart Turn's confidence, it never decides on its own.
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


def turn_complete(text: str, smart_turn: tuple[bool, float] | None, weak_floor: float = 0.95) -> tuple[bool | None, str]:
    """Combine Smart Turn's verdict with the text. Returns (complete, reason).

    smart_turn: (complete, probability) from Smart Turn, or None if it isn't used. Without
    Smart Turn only the strong text signal can mark a turn unfinished.
    """
    if dangling(text):
        return False, f"ends on '{_last_word(text) or text.rstrip()[-1:]}'"
    if smart_turn is None:
        return None, "no smart turn"
    complete, probability = smart_turn
    if not complete:
        return False, f"smart turn {probability:.2f}"
    if missing_end_punctuation(text) and probability < weak_floor:
        return False, f"no end punctuation and smart turn only {probability:.2f}"
    return True, f"smart turn {probability:.2f}"
