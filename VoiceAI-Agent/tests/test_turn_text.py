import pytest

from pipeline.turn_text import dangling, missing_end_punctuation, turn_complete


@pytest.mark.parametrize("text", [
    "Fix the first", "Show me the last", "I want to", "Open the", "Tell me about my",
    "Check the logs and", "Read the file,", "Can you tell me about", "Fix the first.",
])
def test_dangling_endings_are_unfinished(text: str) -> None:
    assert dangling(text)


@pytest.mark.parametrize("text", [
    "Fix the first bug.", "Show me the last three commits.", "What time is it?", "Stop.",
    "Thank you, that's all for now.", "Run all the unit tests", "How many files?", "Do that.",
])
def test_normal_endings_are_not_dangling(text: str) -> None:
    assert not dangling(text)


def test_missing_punctuation_is_only_a_weak_hint() -> None:
    assert missing_end_punctuation("what time is it")
    assert not missing_end_punctuation("What time is it?")
    # Smart Turn very sure: a missing "?" doesn't stop it
    assert turn_complete("what time is it", (True, 0.99))[0] is True
    # Smart Turn only fairly sure + no punctuation: wait
    assert turn_complete("open my project", (True, 0.92))[0] is False
    # punctuation present: Smart Turn's verdict stands
    assert turn_complete("Open my project.", (True, 0.92))[0] is True


def test_strong_signal_overrides_smart_turn_and_works_without_it() -> None:
    assert turn_complete("Fix the first", (True, 0.99)) == (False, "ends on 'first'")
    assert turn_complete("Fix the first", None)[0] is False
    assert turn_complete("Fix the bug.", None)[0] is None  # no Smart Turn: the silence rule decides
    assert turn_complete("Fix the bug.", (False, 0.2))[0] is False
