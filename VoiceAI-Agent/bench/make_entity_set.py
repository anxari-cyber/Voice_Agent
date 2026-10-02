"""Build the entity bench set: numbers, emails, addresses and spellings dictated with pauses.

Usage: python -m bench.make_entity_set
Writes bench/data/commands/entity/ (wav + manifest.jsonl). Each utterance is spoken group by
group with Kokoro and joined with 600-1000 ms of silence between the groups, the way people
dictate. `final_key` is something only the last group contains: if the committed transcript
lacks it, Nexa answered before the user finished (a cut-off).
Then: python -m bench.conversation_test --folder entity --turns 24 --first-words 3
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from config.settings import load_settings
from voice.tts import kokoro_from_settings

UTTERANCES = [
    # phone numbers
    (["My number is zero three zero zero", "two nine nine", "two four six nine."], "2469"),
    (["You can call me on zero three three three", "five one two", "eight eight seven zero."], "8870"),
    (["The office phone is zero two one", "three four five six", "seven eight nine zero."], "7890"),
    (["My WhatsApp is zero three one two", "double four five", "six seven one two."], "6712"),
    (["Call plus nine two", "three zero zero", "one one two", "two six zero nine."], "2609"),
    (["Her mobile number is zero three four five", "nine nine", "one two three four five."], "12345"),
    # emails
    (["My email is nehal dot ansari", "at gmail", "dot com."], "com"),
    (["Send it to info", "at iak", "dot ngo."], "ngo"),
    (["The address is sara underscore khan", "at yahoo", "dot com."], "com"),
    (["Write to ahmed", "at outlook", "dot com."], "com"),
    (["Email me at contact", "at khair labs", "dot org."], "org"),
    # addresses
    (["The address is house number twelve,", "street four, block B,", "Gulshan e Iqbal, Karachi."], "iqbalkarachi"),
    (["I live at flat three oh two,", "Clifton block five,", "Karachi."], "5karachi"),
    (["Our office is R five ten slash fifteen,", "Federal B Area,", "Karachi."], "areakarachi"),
    (["Deliver it to plot number forty five,", "sector eleven, North Karachi,", "near the main road."], "road"),
    (["The school is in sector five J,", "New Karachi Town,", "Karachi."], "townkarachi"),
    # account / ID numbers
    (["My account number is zero one zero one", "zero one eight three", "five three."], "53"),
    (["The reference number is four four seven", "two nine one", "zero zero eight."], "008"),
    (["My CNIC is four two one zero one", "one two three four five six seven", "one."], "45671"),
    (["The order ID is seven seven three", "nine one four."], "914"),
    (["The PIN code is one nine", "eight seven."], "87"),
    # spellings
    (["My name is spelled N", "E H", "A L."], "nehal"),
    (["The city is spelled K A", "R A", "C H I."], "karachi"),
    (["Spell it like this: I", "Q B", "A L."], "iqbal"),
]
PAUSES_S = (0.6, 0.8, 1.0, 0.7, 0.9)


def to_16k(audio: np.ndarray, rate: int) -> np.ndarray:
    positions = np.linspace(0, len(audio) - 1, int(len(audio) * 16_000 / rate))
    return np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)


def main() -> None:
    settings = load_settings()
    tts = kokoro_from_settings(settings)
    tts.warm_up()
    folder = Path("bench/data/commands/entity")
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for index, (groups, key) in enumerate(UTTERANCES, 1):
        parts = []
        for g, text in enumerate(groups):
            parts.append(to_16k(tts.synthesize(text), tts.sample_rate))
            if g < len(groups) - 1:
                parts.append(np.zeros(int(PAUSES_S[(index + g) % len(PAUSES_S)] * 16_000), dtype=np.float32))
        lead, tail = np.zeros(8000, np.float32), np.zeros(11200, np.float32)
        audio = np.concatenate([lead, *parts, tail])
        name = f"{index:02d}.wav"
        with wave.open(str(folder / name), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(16_000)
            file.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        records.append({"file": name, "text": " ".join(groups), "groups": groups, "final_key": key,
                        "speech_end_sample": len(audio) - len(tail)})
    (folder / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    print(f"wrote {len(records)} entity utterances to {folder}")


if __name__ == "__main__":
    main()
