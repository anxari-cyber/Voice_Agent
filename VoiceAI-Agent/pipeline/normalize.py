"""Turn text into something the voice can say (roadmap Step 2.3, the speakable-text normaliser).

Runs on every clause right before TTS; the text on screen and in memory keeps its formatting.

- Emoji and pictographs are removed generically, by Unicode category, not with a hard-coded
  list: "Symbol, other" (So) and "Symbol, modifier" (Sk, includes skin tones), plus the
  invisible glue of emoji sequences: zero-width joiner, variation selectors, the keycap mark,
  tag characters (subdivision flags). Country flags are pairs of regional indicators (So).
  A few So symbols that carry meaning in speech are spoken instead (°, ™...).
- Markdown symbols are removed: **bold**, *italic*, `code`, ~~strike~~, # headings, list
  markers, > quotes, table pipes; [link text](url) keeps the text, a bare URL keeps its domain.
"""

from __future__ import annotations

import re
import unicodedata

SPOKEN_SYMBOLS = {"°": " degrees ", "™": "", "®": "", "©": "", "℃": " degrees Celsius ", "℉": " degrees Fahrenheit "}
GLUE = {0x200D, 0x20E3, 0x200B, 0x2060}  # ZWJ, keycap, zero-width space, word joiner


def _is_pictograph(char: str) -> bool:
    code = ord(char)
    if code in GLUE or 0xFE00 <= code <= 0xFE0F or 0xE0000 <= code <= 0xE007F or 0xE0100 <= code <= 0xE01EF:
        return True
    return unicodedata.category(char) in ("So", "Sk", "Cs", "Co")


def strip_pictographs(text: str) -> str:
    text = re.sub(r"\s*°\s*C\b", " degrees Celsius", text)
    text = re.sub(r"\s*°\s*F\b", " degrees Fahrenheit", text)
    out = []
    for char in text:
        if char in SPOKEN_SYMBOLS:
            out.append(SPOKEN_SYMBOLS[char])
        elif _is_pictograph(char):
            out.append(" ")
        else:
            out.append(char)
    return "".join(out)


def strip_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\((?:[^)]+)\)", r"\1", text)  # [text](url) -> text
    text = re.sub(r"https?://(?:www\.)?([^/\s]+)\S*", r"\1", text)  # bare URL -> its domain
    text = re.sub(r"(?m)^\s{0,3}(#{1,6}|>+)\s*", "", text)  # headings, quotes
    text = re.sub(r"(?m)^\s*(?:[-*+•▪◦]|\d{1,3}[.)])\s+", "", text)  # list markers at line start
    text = text.replace("```", " ").replace("`", "").replace("~~", "")
    text = text.replace("*", "")
    text = re.sub(r"(?<!\w)_+|_+(?!\w)", "", text)  # _italic_ / __bold__, keeps snake_case
    text = re.sub(r"\s*\|\s*", ", ", text.strip("| "))  # table cells
    return text


def speakable(text: str) -> str:
    """The text to synthesise, or "" if nothing speakable is left."""
    text = strip_markdown(strip_pictographs(text))
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)  # "Hello 😊 !" -> "Hello!"
    text = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", text)  # leftover ", ," from removed items
    text = text.strip(" ,;:")
    return text if re.search(r"\w", text) else ""
