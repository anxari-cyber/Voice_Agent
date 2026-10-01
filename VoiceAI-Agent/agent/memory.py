"""Conversation history for the Voice Brain, kept within a token budget.

Ollama has no tokenize endpoint, so token counts are estimated by `TokenEstimator`, which
calibrates itself from Ollama's real `prompt_eval_count` after every reply. It starts
conservative (3 characters per token) and never assumes more than MAX_CHARS_PER_TOKEN, so an
odd measurement can't make it under-count and overflow num_ctx.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

MESSAGE_OVERHEAD = 5  # <|im_start|>role\n ... <|im_end|>\n
START_CHARS_PER_TOKEN = 3.0  # safe start (real Qwen English is ~4)
MIN_CHARS_PER_TOKEN = 2.0  # most conservative the estimate gets (code, symbols, Urdu)
MAX_CHARS_PER_TOKEN = 4.0  # safe floor on the token estimate: never assume denser text than this
SAFETY = 0.9  # use 90% of the measured ratio, so the estimate stays above the real count


class TokenEstimator:
    def __init__(self, chars_per_token: float = START_CHARS_PER_TOKEN, smoothing: float = 0.3) -> None:
        self.measured = chars_per_token  # running average of observed chars per token
        self.smoothing = smoothing
        self.samples = 0
        self._lock = threading.Lock()

    @property
    def chars_per_token(self) -> float:
        """Ratio actually used: measured ratio minus a safety margin, clamped to a safe range."""
        return min(MAX_CHARS_PER_TOKEN, max(MIN_CHARS_PER_TOKEN, self.measured * SAFETY))

    def tokens(self, text: str) -> int:
        return int(len(text) / self.chars_per_token) + 1 + MESSAGE_OVERHEAD

    def messages_tokens(self, messages: list[dict]) -> int:
        return sum(self.tokens(m.get("content", "")) for m in messages)

    def calibrate(self, messages: list[dict], prompt_eval_count: int) -> None:
        """Learn from one real request: `prompt_eval_count` is Ollama's count for `messages`."""
        chars = sum(len(m.get("content", "")) for m in messages)
        text_tokens = prompt_eval_count - MESSAGE_OVERHEAD * len(messages)
        if chars < 200 or text_tokens <= 0:  # too small to say anything reliable
            return
        observed = chars / text_tokens
        with self._lock:
            if self.samples == 0:
                self.measured = min(self.measured, observed)  # first sample: only get safer fast
            self.measured += self.smoothing * (observed - self.measured)
            self.samples += 1


DEFAULT_ESTIMATOR = TokenEstimator()


def estimate_tokens(text: str) -> int:
    return DEFAULT_ESTIMATOR.tokens(text)


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str

    def as_message(self) -> dict:
        return {"role": self.role, "content": self.content}


class Memory:
    """Turn history. Trimming happens in blocks (see `messages`) so the prompt prefix, and with
    it Ollama's prompt cache, stays the same for many turns instead of shifting every turn."""

    def __init__(self, estimator: TokenEstimator | None = None, trim_to: float = 0.6) -> None:
        self.turns: list[Turn] = []
        self.estimator = estimator or DEFAULT_ESTIMATOR
        self.trim_to = trim_to  # after a trim, history uses at most this share of the budget
        self._first = 0  # index of the oldest turn still sent (only ever moves forward)
        self.trims = 0

    def add_user(self, text: str) -> None:
        self.turns.append(Turn("user", text))

    def add_assistant(self, text: str) -> None:
        self.turns.append(Turn("assistant", text))

    def truncate_last_assistant(self, spoken_text: str) -> None:
        """Keep only what the user actually heard of the last answer (barge-in).

        If nothing was heard, the answer is removed completely.
        """
        for index in range(len(self.turns) - 1, -1, -1):
            if self.turns[index].role == "assistant":
                if spoken_text.strip():
                    self.turns[index].content = spoken_text.strip()
                else:
                    del self.turns[index]
                    if index < self._first:
                        self._first -= 1
                return

    def clear(self) -> None:
        self.turns.clear()
        self._first = 0

    def messages(self, budget_tokens: int) -> list[dict]:
        """The recent turns that fit in `budget_tokens`, oldest first.

        Block trimming: while the history fits, nothing is dropped. When it no longer fits, the
        oldest turns are dropped until it uses at most `trim_to` of the budget, in one go. The
        start then stays put for many turns, so every request shares the cached prefix
        (dropping one turn per request would change the prompt from the first message on and
        miss the cache every turn). Consecutive same-role turns are merged, and the history
        never starts with an assistant turn.
        """
        cost = [self.estimator.tokens(turn.content) for turn in self.turns]
        if sum(cost[self._first:]) > budget_tokens:
            target = budget_tokens * self.trim_to
            while self._first < len(self.turns) and sum(cost[self._first:]) > target:
                self._first += 1
            self.trims += 1
        while self._first < len(self.turns) and self.turns[self._first].role == "assistant":
            self._first += 1
        kept = merge_same_role([turn.as_message() for turn in self.turns[self._first:]])
        while kept and sum(self.estimator.tokens(m["content"]) for m in kept) > budget_tokens:
            kept.pop(0)  # a single huge turn: last resort
        while kept and kept[0]["role"] == "assistant":
            kept.pop(0)
        return kept


def merge_same_role(messages: list[dict]) -> list[dict]:
    """Join consecutive messages from the same speaker into one (speech fragments -> sentence)."""
    merged: list[dict] = []
    for message in messages:
        if merged and merged[-1]["role"] == message["role"] and message["role"] != "system":
            merged[-1] = {**merged[-1], "content": f"{merged[-1]['content']} {message['content']}".strip()}
        else:
            merged.append(dict(message))
    return merged
