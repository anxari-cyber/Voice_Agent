"""Build the barge-in bench set (plan 1b step 4): the user's side of the conversation.

The user's voice is a different Kokoro voice than Nexa's (am_michael, downloaded once; falls
back to af_heart sped up), so the echo canceller and the echo metric can't confuse the two.
Coughs, clicks and a knock are synthesised (no words: false interruptions).

Writes bench/data/bargein/clips/*.wav (16 kHz) and bench/data/bargein/set.json.
Usage: python -m bench.make_bargein_set
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from bench.make_entity_set import to_16k
from config.settings import load_settings
from voice.tts import kokoro_from_settings

FOLDER = Path("bench/data/bargein")
USER_VOICE = "am_michael"

# (ask, seconds of Nexa's answer before the interruption, interruption, words the follow-up answer
# must contain (any of; empty = only "it answered the new question"))
INTERRUPTIONS = [
    ("Tell me about the solar system in a few sentences.", 2.0, "Wait, just tell me which planet is the biggest.", ["jupiter"]),
    ("Explain how to make tea step by step.", 2.5, "No, I mean green tea.", ["green"]),
    ("What can you help me with?", 1.5, "Okay stop, what is seventeen times six?", ["102", "one hundred and two", "one hundred two"]),
    ("Give me three tips to sleep better.", 3.0, "What was the first tip again?", []),
    ("Tell me about Pakistan.", 2.0, "Sorry, I meant its capital only.", ["islamabad"]),
    ("How do I save water at home?", 2.0, "Thank you, that's enough.", []),
    ("Explain how a car engine works.", 2.5, "Actually, what is the capital of France?", ["paris"]),
    ("Tell me a long story about a brave cat.", 3.0, "Stop. What is two plus two?", ["four", "4"]),
    ("Describe the water cycle in detail.", 2.0, "Wait, how many days are in a week?", ["seven", "7"]),
    ("Give me a summary of World War Two.", 3.5, "Never mind, what color is the sky on a clear day?", ["blue"]),
    ("Explain photosynthesis.", 1.5, "Hold on, which gas do plants release?", ["oxygen"]),
    ("Tell me about the history of the internet.", 2.5, "Sorry, who invented the telephone?", ["bell"]),
    ("List some healthy breakfast ideas.", 2.0, "Just one idea please, the quickest one.", []),
    ("How do airplanes fly?", 3.0, "Wait, what is the tallest mountain in the world?", ["everest"]),
    ("Explain what machine learning is.", 2.0, "No, explain it to a five year old.", []),
    ("Tell me about the Roman Empire.", 2.5, "Stop, what is the largest ocean?", ["pacific"]),
    ("Describe how to plant a tree.", 1.5, "Actually, how many legs does a spider have?", ["eight", "8"]),
    ("Explain how vaccines work.", 3.0, "Hang on, what is the boiling point of water in Celsius?", ["100", "hundred"]),
    ("Tell me about the moon.", 2.0, "Quick question, what is the capital of Japan?", ["tokyo"]),
    ("Give me tips for learning a new language.", 2.5, "Wait, how many continents are there?", ["seven", "7"]),
]
BACKCHANNELS = ["Mm-hmm.", "Okay.", "Yeah.", "Right.", "Uh-huh.", "Yeah, yeah."]
BACKCHANNEL_ASKS = ["Tell me about the history of tea.", "Describe a walk along the beach.",
                    "Explain how bees make honey.", "Tell me about the city of Lahore.",
                    "Describe how bread is baked.", "Tell me about elephants.",
                    "Explain how rain forms.", "Describe a busy railway station.", "Tell me about chess."]
LONG_ASKS = ["Tell me a long story about a lighthouse keeper.",
             "Describe a walk through a busy market in Karachi in detail.",
             "Tell me a long story about a robot learning to paint.",
             "Explain in detail how rivers form and change over time.",
             "Tell me a long story about two friends crossing a desert.",
             "Describe the four seasons in detail.",
             "Tell me a long story about a girl who builds a boat."]
# The model sometimes refuses to repeat an account number: the bench tries these in turn.
PROTECTED_ASKS = ["I'll tell you my account number: 4012 8888 8888 1881. Read it back slowly, digit groups please.",
                  "Our bank account number is 4012 8888 8888 1881. Please repeat it back to me so I can check it."]


def save(name: str, audio: np.ndarray) -> str:
    path = FOLDER / "clips" / f"{name}.wav"
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16_000)
        file.writeframes(pcm.tobytes())
    return path.name


def noises(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """A cough (two bursts of band-limited noise), a click and a knock: no words."""
    def burst(ms: int, decay: float, low: int, high: int, level: float) -> np.ndarray:
        n = 16 * ms
        spectrum = np.fft.rfft(rng.standard_normal(n))
        freqs = np.fft.rfftfreq(n, 1 / 16_000)
        spectrum[(freqs < low) | (freqs > high)] = 0
        audio = np.fft.irfft(spectrum, n) * np.exp(-np.arange(n) / (n * decay))
        return (audio / (np.abs(audio).max() + 1e-9) * level).astype(np.float32)

    cough = np.concatenate([burst(180, 0.35, 300, 3500, 0.5), np.zeros(1600, np.float32), burst(140, 0.3, 300, 3000, 0.35)])
    click = burst(6, 0.3, 1000, 7000, 0.6)
    knock = np.concatenate([burst(40, 0.15, 80, 900, 0.7), np.zeros(2400, np.float32), burst(40, 0.15, 80, 900, 0.6)])
    return {"cough": cough, "click": click, "knock": knock}


def main() -> None:
    settings = load_settings()
    tts = kokoro_from_settings(settings)
    tts.warm_up()
    voice = USER_VOICE
    try:
        tts.voice_pack = tts._pipeline.load_voice(USER_VOICE).to(tts.device)
    except Exception as error:  # noqa: BLE001 - offline: same voice, faster
        print(f"could not load {USER_VOICE} ({error}); using {settings.tts_voice} at 1.15x")
        tts.config.speed, voice = 1.15, settings.tts_voice
    (FOLDER / "clips").mkdir(parents=True, exist_ok=True)

    def say(name: str, text: str) -> dict:
        audio = to_16k(tts.synthesize(text), tts.sample_rate)
        audio = audio / (np.abs(audio).max() + 1e-9) * 0.5  # same level for every clip
        return {"file": save(name, audio), "text": text, "seconds": round(len(audio) / 16_000, 2)}

    data = {"user_voice": voice, "interruptions": [], "backchannels": [], "noises": [], "long_asks": [],
            "backchannel_asks": [], "protected": {}}
    for i, (ask, after, interrupt, expect) in enumerate(INTERRUPTIONS, 1):
        data["interruptions"].append({"ask": say(f"int{i:02d}_ask", ask), "after_s": after,
                                      "interrupt": say(f"int{i:02d}_cut", interrupt), "expect": expect})
    for i, text in enumerate(BACKCHANNELS, 1):
        data["backchannels"].append(say(f"bc{i:02d}", text))
    for name, audio in noises(np.random.default_rng(7)).items():
        data["noises"].append({"file": save(name, audio), "text": "", "seconds": round(len(audio) / 16_000, 2)})
    for i, text in enumerate(LONG_ASKS, 1):
        data["long_asks"].append(say(f"long{i:02d}", text))
    for i, text in enumerate(BACKCHANNEL_ASKS, 1):
        data["backchannel_asks"].append(say(f"bcask{i:02d}", text))
    data["protected"] = {"asks": [say(f"prot_ask{i}", text) for i, text in enumerate(PROTECTED_ASKS, 1)],
                         "interrupt": say("prot_cut", "Wait.")}
    (FOLDER / "set.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    durations = {d["text"]: d["seconds"] for d in data["backchannels"]}
    print(f"voice {voice}; {len(INTERRUPTIONS)} interruptions; backchannels {durations}")


if __name__ == "__main__":
    main()
