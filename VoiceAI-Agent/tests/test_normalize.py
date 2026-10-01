import pytest

from pipeline.normalize import speakable


@pytest.mark.parametrize("text, spoken", [
    ("Hello! 😊", "Hello!"),
    ("Hi there 😊😊 how are you?", "Hi there how are you?"),
    ("Great job 👍🏽!", "Great job!"),  # skin-tone modifier
    ("Family: 👨‍👩‍👧‍👦 all good.", "Family: all good."),  # ZWJ sequence
    ("I ❤️ Karachi.", "I Karachi."),  # heart + variation selector
    ("Press 1️⃣ to start.", "Press 1 to start."),  # keycap sequence keeps the digit
    ("Made in 🇵🇰 with love.", "Made in with love."),  # flag = regional indicators
    ("Scotland 🏴󠁧󠁢󠁳󠁣󠁴󠁿 is cold.", "Scotland is cold."),  # tag sequence
    ("Done ✅ and ✨ shiny.", "Done and shiny."),
    ("Sunny ☀ today.", "Sunny today."),
    ("It is 25°C outside.", "It is 25 degrees Celsius outside."),
    ("Turn it 90° left.", "Turn it 90 degrees left."),
    ("😀🎉", ""),  # nothing left to say
])
def test_emoji_and_pictographs_are_removed(text: str, spoken: str) -> None:
    assert speakable(text) == spoken


@pytest.mark.parametrize("text, spoken", [
    ("This is **very** important.", "This is very important."),
    ("Use the *quick* option.", "Use the quick option."),
    ("Run `git status` now.", "Run git status now."),
    ("## Steps", "Steps"),
    ("- open the folder", "open the folder"),
    ("2. run the tests", "run the tests"),
    ("> quoted line", "quoted line"),
    ("~~old~~ new", "old new"),
    ("See [our site](https://iak.ngo/about) for more.", "See our site for more."),
    ("Visit https://www.iak.ngo/projects/shop today.", "Visit iak.ngo today."),
    ("Edit my_config_file now.", "Edit my_config_file now."),  # snake_case kept
    ("| Name | Age |", "Name, Age"),
    ("Price: Rs. 500 + tax = 600 $", "Price: Rs. 500 + tax = 600 $"),  # currency and math kept
])
def test_markdown_symbols_are_removed(text: str, spoken: str) -> None:
    assert speakable(text) == spoken


def test_plain_text_is_unchanged() -> None:
    text = "Idara Al-Khair was founded in 1987, in Karachi."
    assert speakable(text) == text


def test_the_tts_worker_speaks_the_cleaned_text_but_keeps_the_original() -> None:
    import numpy as np

    from pipeline.tts_worker import TTSWorker

    spoken: list[str] = []

    class RecordingTTS:
        sample_rate = 24_000

        def synthesize_stream(self, text):
            spoken.append(text)
            if text:
                yield np.zeros(240, dtype=np.float32)

        def cancel(self):
            pass

    class Sink:
        def play(self, audio):
            pass

    worker = TTSWorker(RecordingTTS(), Sink())
    worker.new_turn()
    worker.submit("Sure! 😊 Here is **the** answer.")
    worker.submit("🎉🎉")
    assert worker.wait_idle(5)
    worker.close()
    assert spoken == ["Sure! Here is the answer.", ""]
    assert worker.clauses[0].text == "Sure! 😊 Here is **the** answer."  # screen/memory keep it
