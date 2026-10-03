"""Custom vocabulary (no lists in code) and plan A5 "please repeat" (confidence based)."""

from pipeline.orchestrator import unsure_words
from pipeline.vocabulary import Vocabulary, extract_terms, spelled_words

PAGE = """---
source: x
---
# About Us
Founded in 1987, Idara Al-Khair Welfare Society serves families in Karachi. The schools of
Idara Al-Khair teach children in Karachi and in Tharparkar. Donate to Idara Al-Khair today.
Learn More. Visit the IAK campus to learn more. The IAK campus is in North Karachi. Learn More.
"""


def test_terms_come_from_the_texts_and_ordinary_title_case_words_are_dropped() -> None:
    terms = extract_terms([PAGE], min_count=2)
    assert "Idara Al-Khair" in terms and "Karachi" in terms and "IAK" in terms
    assert "Learn More" not in terms  # "learn" / "more" also appear in lower case
    assert "Founded" not in terms  # a capital at a sentence start says nothing
    assert "Tharparkar" not in extract_terms([PAGE], min_count=2)  # only once: below min_count
    ordinary = ({"north"}, set())
    assert "North Karachi" in extract_terms([PAGE + "We work in North Karachi."], min_count=2, known=ordinary)


def test_empty_vocabulary_changes_nothing(tmp_path) -> None:
    vocab = Vocabulary(tmp_path / "missing.json")
    words = [("Idara", -2.0), ("al", -2.0), ("Kher", -2.0)]
    assert vocab.terms == [] and vocab.correct(words) == words and vocab.prompt_hint(10) == ""
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert Vocabulary(broken).terms == []


def test_unsure_words_that_sound_like_a_term_are_corrected(tmp_path) -> None:
    vocab = Vocabulary(tmp_path / "v.json", match=0.8, unsure=-0.5)
    vocab.set_auto(["Idara Al-Khair", "Tharparkar"])
    words = [("Tell", 0.0), ("me", 0.0), ("about", 0.0), ("Idara", -0.1), ("al", -0.9), ("Kher.", -1.2)]
    assert [w for w, _ in vocab.correct(words)] == ["Tell", "me", "about", "Idara Al-Khair."]
    assert vocab.correct(words)[-1][1] == 0.0  # corrected = sure now (no "please repeat" for it)
    sure = [("Tell", 0.0), ("me", 0.0), ("about", 0.0), ("Idara", 0.0), ("al", 0.0), ("Kher.", 0.0)]
    assert vocab.correct(sure) == sure  # the recogniser was sure: leave it
    assert [w for w, _ in vocab.correct([("Thar", -1.0), ("Parker", -1.0)])] == ["Tharparkar"]


def test_settings_edits_keep_manual_and_removed_terms(tmp_path) -> None:
    vocab = Vocabulary(tmp_path / "v.json")
    vocab.set_auto(["Karachi", "Learn More"])
    vocab.set_terms(["Karachi", "Nehal Ansari"])  # removed "Learn More", added a name
    vocab.set_auto(["Karachi", "Learn More", "Sindh"])  # a rebuild doesn't bring it back
    reloaded = Vocabulary(tmp_path / "v.json")
    assert reloaded.terms == ["Nehal Ansari", "Karachi", "Sindh"]
    assert reloaded.add_told("Nehal") and not reloaded.add_told("nehal")
    assert "Nehal" in Vocabulary(tmp_path / "v.json").terms


def test_spelled_names_are_found() -> None:
    assert spelled_words("My name is spelled N E H A L.") == ["Nehal"]
    assert spelled_words("The city is spelled K-A-R-A-C-H-I") == ["Karachi"]
    assert spelled_words("I want a cup of tea") == []


def test_please_repeat_needs_enough_unsure_words() -> None:
    rule = (-1.0, 2, 0.3)
    assert unsure_words([("What", 0.0), ("is", 0.0), ("the", 0.0), ("capital", 0.0)], rule) == ()
    assert unsure_words([("What", 0.0), ("is", 0.0), ("zorbo", -2.0), ("blick", -1.5)], rule) == ("zorbo", "blick")
    assert unsure_words([("zorbo", -2.0)] + [("ok", 0.0)] * 9, rule) == ()  # one unsure word is not enough
    assert unsure_words([("zorbo", -2.0), ("blick", -2.0)] + [("ok", 0.0)] * 9, rule) == ()  # 2/11 < 30 %
    assert unsure_words([("zorbo", -2.0), ("blick", -2.0)], None) == ()  # rule off


def test_unsure_words_reach_the_model_but_not_the_memory_and_never_twice_in_a_row() -> None:
    import asyncio
    import time

    from pipeline.events import SoftEnd, TurnCommit
    from tests.test_speculation import make

    t0 = time.perf_counter()
    script = [(0.0, SoftEnd("what is zorbo blick", t0, t0, True, True, 0.99, unsure=("zorbo", "blick"))),
              (0.2, TurnCommit("what is zorbo blick", t0, t0, 0.0, unsure=("zorbo", "blick"))),
              (0.8, SoftEnd("zorbo blick again", t0, t0, True, True, 0.99, unsure=("zorbo", "blick"))),
              (0.2, TurnCommit("zorbo blick again", t0, t0, 0.0, unsure=("zorbo", "blick")))]
    orch, llm, _ = make(script)
    asyncio.run(asyncio.wait_for(orch.run(max_turns=2), 10))
    orch.close()
    prompts = llm.prompts
    assert prompts[0].endswith("[unsure words: zorbo, blick]")
    assert prompts[-1] == "zorbo blick again"  # at most one note in a row (repeat_max_in_row=1)
    assert [t.content for t in orch.memory.turns if t.role == "user"] == ["what is zorbo blick", "zorbo blick again"]
