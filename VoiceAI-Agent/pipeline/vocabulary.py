"""Custom vocabulary: names, places and terms Nexa should recognise (plan step 5, hot-words).

Nothing is listed in code. The terms live in a user-editable file (settings.vocabulary_file,
also editable in Nexa's Settings window) with four lists:
- "auto": built from the knowledge pages and your documents folder (`build`): phrases written
  with capitals in the middle of sentences at least `min_count` times, and acronyms. A phrase
  whose words all also appear in lower case in the same texts is ordinary words in title case
  ("Learn More", "Bank Transfer"), not a name; so is one whose words are all ordinary words in
  the TTS pronunciation dictionary (lower-case entry, no capitalised proper-noun entry).
- "told": names you spelled to Nexa ("my name is spelled N E H A L" -> "Nehal").
- "manual": what you typed in Settings.
- "removed": auto / told terms you deleted in Settings (a rebuild doesn't bring them back).

Use: an unsure word (the recogniser's log-probability below `unsure`) or a run of words that
sounds like a known term (letter similarity >= `match`) is replaced by that term, and the first
terms are listed for the language model. With an empty list nothing changes.
"""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

LISTS = ("manual", "told", "auto", "removed")
WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
PHRASE = re.compile(r"(?<![\w-])((?:[A-Z][\w]*(?:-[A-Z]?[\w]+)*)(?:[ 	]+(?:[A-Z][\w]*(?:-[A-Z]?[\w]+)*)){0,3})")
SENTENCE_START = re.compile(r"(^|[.!?:;\n#>*\-|]\s*)$")


def _key(text: str) -> str:
    """Letters only, lower case: 'Al-Khair' == 'al khair' == 'Alkhair'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def dictionary() -> tuple[set[str], set[str]]:
    """(ordinary words, proper nouns) from the TTS pronunciation dictionary, if installed."""
    words: set[str] = set()
    try:
        from importlib import resources

        data = resources.files("misaki") / "data"
        for name in ("us_gold.json", "us_silver.json"):
            words.update(json.loads((data / name).read_text(encoding="utf-8")))
    except (ImportError, OSError, ValueError, ModuleNotFoundError):
        return set(), set()
    return {w for w in words if w.islower()}, {w for w in words if w[:1].isupper()}


def extract_terms(texts: list[str], min_count: int = 2, max_terms: int = 300,
                  known: tuple[set[str], set[str]] | None = None) -> list[str]:
    """Names and terms in `texts`, most frequent first (see the module docstring). `known` =
    (ordinary words, proper nouns), e.g. from `dictionary()`; empty = texts only."""
    ordinary, proper = known or (set(), set())
    lower_words = Counter()
    phrases = Counter()
    spelling: dict[str, str] = {}
    bodies = []
    for text in texts:
        body = re.sub(r"^---.*?---", "", text, flags=re.DOTALL)  # front matter
        body = re.sub(r"https?://\S+|\S+@\S+", " ", body)
        lower_words.update(w for w in WORD.findall(body) if w.islower())
        bodies.append(body)
    for body in bodies:
        for match in PHRASE.finditer(body):
            phrase = re.sub(r"['’]s$", "", match.group(1).strip())
            if SENTENCE_START.search(body[: match.start()]):
                if " " not in phrase:
                    continue  # one capitalised word at a sentence start says nothing
                first, rest = phrase.split(" ", 1)  # "At Idara Al-Khair": the first word is just capitalised
                if first.lower() in lower_words or (first.lower() in ordinary and first not in proper):
                    phrase = rest
            key = _key(phrase)
            if len(key) < 2:
                continue
            phrases[key] += 1
            spelling.setdefault(key, phrase)
    terms = []
    for key, count in phrases.most_common():
        phrase = spelling[key]
        if count < min_count:
            continue
        parts = [w for w in re.split(r"[ -]+", phrase) if len(w) > 1]
        if not phrase.isupper() and all(
                w.lower() in lower_words or (w.lower() in ordinary and w.capitalize() not in proper) for w in parts):
            continue  # ordinary words in title case (headings, buttons)
        terms.append(phrase)
        if len(terms) >= max_terms:
            break
    return terms


def spelled_words(text: str) -> list[str]:
    """Words spelled letter by letter: 'spelled N E H A L' / 'N-E-H-A-L' -> ['Nehal']."""
    found = []
    for run in re.findall(r"(?<![A-Za-z])((?:[A-Za-z][\s.,-]+){2,}[A-Za-z])(?![A-Za-z])", text):
        letters = re.findall(r"[A-Za-z]", run)
        if len(letters) >= 3 and all(len(p) == 1 for p in re.findall(r"[A-Za-z]+", run)):
            found.append("".join(letters).capitalize())
    return found


class Vocabulary:
    def __init__(self, path: Path | str | None = None, match: float = 0.8, unsure: float = -0.5) -> None:
        self.path = Path(path) if path else None
        self.match = match
        self.unsure = unsure
        self._lock = threading.Lock()
        self.data: dict[str, list[str]] = {name: [] for name in LISTS}
        self.load()

    # -- the file ---------------------------------------------------------------------------------
    def load(self) -> None:
        data = {name: [] for name in LISTS}
        if self.path is not None and self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                data.update({k: [str(t) for t in saved.get(k, [])] for k in LISTS})
            except (OSError, ValueError, AttributeError):
                pass  # a broken file must not stop Nexa: behave as empty
        with self._lock:
            self.data = data

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            text = json.dumps(self.data, indent=1, ensure_ascii=False)
        self.path.write_text(text, encoding="utf-8")

    @property
    def terms(self) -> list[str]:
        """manual + told + auto, without removed ones and duplicates."""
        with self._lock:
            removed = {_key(t) for t in self.data["removed"]}
            seen, out = set(), []
            for name in ("manual", "told", "auto"):
                for term in self.data[name]:
                    key = _key(term)
                    if key and key not in removed and key not in seen:
                        seen.add(key)
                        out.append(term)
            return out

    def set_auto(self, terms: list[str]) -> None:
        with self._lock:
            self.data["auto"] = list(terms)
        self.save()

    def add_told(self, term: str) -> bool:
        key = _key(term)
        with self._lock:
            if not key or any(_key(t) == key for t in self.data["told"] + self.data["manual"]):
                return False
            self.data["told"].append(term)
            self.data["removed"] = [t for t in self.data["removed"] if _key(t) != key]
        self.save()
        return True

    def set_terms(self, lines: list[str]) -> None:
        """What the Settings window shows and saves: the effective list, one term per line.
        New lines become manual terms; auto / told terms that were deleted become removed."""
        wanted = [line.strip() for line in lines if line.strip()]
        keys = {_key(t) for t in wanted}
        with self._lock:
            known = {_key(t) for t in self.data["auto"] + self.data["told"]}
            self.data["manual"] = [t for t in wanted if _key(t) not in known]
            self.data["removed"] = [t for t in self.data["auto"] + self.data["told"] if _key(t) not in keys]
        self.save()

    # -- use --------------------------------------------------------------------------------------
    def correct(self, words: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Words of a transcript with their confidence -> the same, unsure stretches that sound
        like a known term replaced by it (and then counted as sure). Unchanged when the list is
        empty."""
        terms = self.terms
        if not terms or not words:
            return list(words)
        by_length: dict[int, list[tuple[str, str]]] = {}
        for term in terms:
            by_length.setdefault(len(term.split()), []).append((_key(term), term))
        longest = max(by_length)
        out: list[tuple[str, float]] = []
        i = 0
        while i < len(words):
            replaced = False
            for size in range(min(longest + 1, len(words) - i), 0, -1):
                span = words[i : i + size]
                if not any(low < self.unsure for _, low in span):
                    continue
                key = _key(" ".join(w for w, _ in span))
                best, ratio = None, 0.0
                for n in (size - 1, size, size + 1):  # the recogniser may split / join words
                    for term_key, term in by_length.get(n, []):
                        r = SequenceMatcher(None, key, term_key).ratio()
                        if r > ratio:
                            best, ratio = term, r
                if best is not None and ratio >= self.match and key != _key(best):
                    tail = re.search(r"[.,!?;:]+$", span[-1][0])
                    out.append((best + (tail.group(0) if tail else ""), 0.0))
                    i += size
                    replaced = True
                    break
            if not replaced:
                out.append(words[i])
                i += 1
        return out

    def prompt_hint(self, count: int) -> str:
        terms = self.terms[:count]
        if not terms:
            return ""
        return ("Names and terms the user may say (speech recognition can garble them): "
                + ", ".join(terms) + ".")


def source_texts(folders: list[Path]) -> list[str]:
    texts = []
    for folder in folders:
        if folder is None or not Path(folder).exists():
            continue
        for path in sorted(Path(folder).rglob("*")):
            if path.suffix.lower() in (".md", ".txt") and path.is_file():
                try:
                    texts.append(path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError):
                    continue
    return texts


def from_settings(settings, rebuild: bool | None = None) -> Vocabulary:
    """The vocabulary file; the auto list is rebuilt when a source is newer than the file."""
    vocabulary = Vocabulary(settings.vocabulary_file, settings.vocabulary_match, settings.vocabulary_unsure_logprob)
    folders = [*settings.vocabulary_sources, *([settings.documents_dir] if settings.documents_dir else [])]
    if rebuild is None:
        built = settings.vocabulary_file.stat().st_mtime if settings.vocabulary_file.exists() else 0.0
        newest = max((p.stat().st_mtime for f in folders if f and Path(f).exists()
                      for p in Path(f).rglob("*") if p.is_file()), default=0.0)
        rebuild = newest > built
    if rebuild:
        vocabulary.set_auto(extract_terms(source_texts(folders), settings.vocabulary_min_count,
                                          settings.vocabulary_max_terms, dictionary()))
    return vocabulary


if __name__ == "__main__":  # python -m pipeline.vocabulary  (rebuild the auto list now)
    from config.settings import load_settings

    vocab = from_settings(load_settings(), rebuild=True)
    print(f"{len(vocab.terms)} terms in {vocab.path}: {', '.join(vocab.terms[:40])}")
