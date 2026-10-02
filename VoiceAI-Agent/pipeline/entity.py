"""Entity mode: more patience while the user dictates a number, email, address or spelling.

People pause between digit groups ("0300 ... 299 ... 2469"), and Smart Turn often calls such a
fragment a finished turn. Entity mode is detected from the *shape* of the transcript, not from a
list of phrases:
- digits: a run of digits / single-digit words (zero, oh, one ... nine, double, triple) with
  >= 5 digits, or >= 3 digits when the text names a field (number, phone, account, code, ...);
- email: an "@", or "at ... dot", the text ending on "at" / "dot", an email field being given
  ("my email is ..."), "underscore", or a pause break before "at" ("info. At ...");
- a field being given ("the address is", "account number:") keeps the turn open as well;
- spelling: >= 3 single letters in a row ("N E H A L");
- address: an address noun followed by a number, or a code like "R-510/15";
- context: Nexa's last turn asked for a number, email, address, account, code or spelling.

While in entity mode Smart Turn alone can't end the turn: a pause needs `entity_wait` (1.2 s),
and a pause right after a digit group / letter / "at" / "dot" needs `entity_max` (1.8 s), unless
the entity already looks complete: then the normal join window applies. Complete = an 11-digit
phone number (12-13 with +92), a 13-digit CNIC, a 4-digit PIN, a 6-digit OTP, or an email whose domain
ends on a known ending ("gmail dot com", "iak.ngo").
The mode only lives for one turn: it's decided again at every soft end.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DIGIT_WORDS = {"zero": 1, "oh": 1, "o": 1, "one": 1, "two": 1, "three": 1, "four": 1, "five": 1,
               "six": 1, "seven": 1, "eight": 1, "nine": 1}
REPEATERS = {"double": 2, "triple": 3}
# Nouns that name a field the user is dictating (feature words, not phrases).
FIELD_WORDS = {"number", "phone", "mobile", "cell", "contact", "whatsapp", "account", "iban", "cnic",
               "id", "code", "pin", "otp", "email", "e-mail", "mail", "address", "postcode", "zip",
               "spell", "spelled", "spelling", "extension", "reference"}
ADDRESS_WORDS = {"house", "street", "road", "block", "sector", "flat", "plot", "floor", "apartment",
                 "lane", "avenue", "phase", "building", "suite", "unit", "gali", "mohalla", "colony"}
EMAIL_FIELDS = {"email", "e-mail", "mail"}
ADDRESS_FIELDS = {"address", "postcode", "zip"}
# "<field> is ...": "my email is", "the address is", "account number:" (a field being given)
FIELD_GIVEN = re.compile(
    r"\b(" + "|".join(sorted(FIELD_WORDS, key=len, reverse=True)) + r")\b(\s+(number|no|code|id))?\s*(is|was|are|:)",
    re.IGNORECASE)
# "at outlook.com", "at iak dot ngo": a domain with a known ending (also without "my email is")
TLDS = ("com", "org", "net", "pk", "ngo", "edu", "gov", "io", "co", "uk", "info", "me", "ai", "dev", "biz")
DOMAIN_END = re.compile(r"(@|\bat\b)\s*[\w-]+(\s*(\.|\bdot\b)\s*[\w-]+)*\s*(\.|\bdot\b)\s*(" + "|".join(TLDS) + r")\W*$",
                        re.IGNORECASE)
PLUS_DIGITS = re.compile(r"(\+|\bplus\b)\s*(\d|(" + "|".join(DIGIT_WORDS) + r")\b)", re.IGNORECASE)
ASK_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(FIELD_WORDS | {"spell", "digits", "numbers"}, key=len, reverse=True)) + r")\b[^.!?]*\?",
    re.IGNORECASE)


@dataclass(frozen=True)
class EntityState:
    kind: str | None = None  # "digits" | "email" | "spelling" | "address" | "context" | None
    trailing: bool = False  # the text ends on a digit group / letter / "at" / "dot"
    complete: bool = False  # the entity already looks finished


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:'[a-z]+)?|\d+|[@]", text)


def _digit_runs(tokens: list[str]) -> list[int]:
    """Digits per run of consecutive digit tokens (numerals and digit words)."""
    runs, count, repeat = [], 0, 1
    for token in tokens:
        low = token.lower()
        if token.isdigit():
            count += len(token) * repeat
            repeat = 1
        elif low in DIGIT_WORDS:
            count += DIGIT_WORDS[low] * repeat
            repeat = 1
        elif low in REPEATERS:
            repeat = REPEATERS[low]
        else:
            if count:
                runs.append(count)
            count, repeat = 0, 1
    if count:
        runs.append(count)
    return runs


def _spelled_run(tokens: list[str]) -> int:
    best = run = 0
    for token in tokens:
        run = run + 1 if len(token) == 1 and token.isalpha() else 0
        best = max(best, run)
    return best


def analyse(text: str, context: str = "") -> EntityState:
    tokens = _tokens(text)
    if not tokens:
        return EntityState()
    low = [t.lower() for t in tokens]
    last = low[-1]
    fields = bool(FIELD_WORDS & set(low))
    runs = _digit_runs(tokens)
    trailing = (tokens[-1].isdigit() or last in DIGIT_WORDS or last in REPEATERS
                or (len(tokens[-1]) == 1 and tokens[-1].isalpha()) or last in ("at", "dot"))
    trailing = trailing and not text.rstrip().endswith(("?", "!"))

    given = FIELD_GIVEN.search(text)
    given_field = given.group(1).lower() if given else ""

    email_at = "@" in text or DOMAIN_END.search(text) is not None or re.search(r"\bat\b.+\bdot\b", text, re.IGNORECASE) is not None
    # "info. At IAC": a pause break right before "at" (dictation), not "look at this"
    ends_at_word = re.search(r"\w[.,]\s+at\s+[\w.]+\W*$", text, re.IGNORECASE) is not None
    email_open = (last in ("at", "dot") or given_field in EMAIL_FIELDS or "underscore" in low
                  or (("@" in text or " at " in text.lower()) and fields and bool(EMAIL_FIELDS & set(low)))
                  or (ends_at_word and not runs and given_field not in ADDRESS_FIELDS))
    if email_at or email_open:
        # finished = "<name> at|@ <domain> dot <tld>" ("nehal.ansari" alone is only the name part)
        domain = re.search(r"(@|\bat\b)\s*\S.*(\bdot\s+[a-z]{2,}|\.[a-z]{2,})\s*\W*$", text, re.IGNORECASE)
        done = (domain is not None and last not in ("at", "dot")) or DOMAIN_END.search(text) is not None
        return EntityState("email", trailing and not done, done)

    plus = PLUS_DIGITS.search(text) is not None
    if runs and (max(runs) >= 5 or (fields and max(runs) >= 3) or plus):
        digits = runs[-1]
        international = re.search(r"(\+|\bplus\b)\s*(9\s*2|nine\s+two)", text, re.IGNORECASE) is not None
        done = (digits == 11 or (digits in (12, 13) and international)  # Pakistani mobile / +92
                or (digits == 13 and "cnic" in low) or (digits == 4 and "pin" in low) or (digits == 6 and "otp" in low))
        return EntityState("digits", trailing and not done, done)

    spelling = any(w.startswith("spell") for w in low)
    # "spelled KA": the recogniser glues spoken letters into one short capitalised word
    glued = spelling and len(tokens[-1]) <= 3 and tokens[-1].isupper()
    if _spelled_run(tokens) >= 3 or glued:
        return EntityState("spelling", trailing or glued)

    if re.search(r"\b[A-Za-z]{0,3}-?\d+\s*/\s*\d+\b", text) or any(
            w in ADDRESS_WORDS and i + 1 < len(tokens) and (tokens[i + 1].isdigit() or low[i + 1] in ("no", "number"))
            for i, w in enumerate(low)):
        return EntityState("address", trailing)

    if given_field or (fields and last in FIELD_WORDS):
        kind = ("address" if given_field in ADDRESS_FIELDS else
                "spelling" if given_field.startswith("spell") or last.startswith("spell") else "digits")
        return EntityState(kind, trailing or last in ("is", "are", "was"))

    if context and ASK_PATTERN.search(context):
        return EntityState("context", trailing)
    return EntityState()
