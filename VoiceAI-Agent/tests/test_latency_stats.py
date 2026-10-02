from bench.latency_stats import compact, distribution, explain, is_cut_off
from metrics.wer import normalize
from pipeline.orchestrator import TurnStats


def test_distribution_has_all_points() -> None:
    dist = distribution([float(v) for v in range(1, 101)])
    assert list(dist) == ["min", "p50", "p90", "p95", "p99", "max"]
    assert dist["min"] == 1 and dist["max"] == 100 and 98 < dist["p99"] < 100
    assert distribution([]) == {}


def test_compact_treats_digits_and_digit_words_the_same() -> None:
    assert compact("zero three zero zero, double four") == compact("0300 44") == "030044"
    assert compact("nehal.ansari@gmail.com") == compact("nehal dot ansari at gmail dot com").replace("dot", "").replace("at", "")


def test_entity_cut_off_uses_the_final_key() -> None:
    said = "My number is zero three zero zero two nine nine two four six nine."
    assert is_cut_off(said, "My number is 0300.", "2469", normalize)
    assert not is_cut_off(said, "My number is 0300 299 2469.", "2469", normalize)
    assert not is_cut_off("Run all the unit tests.", "Run all the unit tests.", None, normalize)


def test_outliers_are_explained_by_their_slowest_stage() -> None:
    turn = TurnStats("hello", speech_end=1.0, final_ready=1.27, commit=3.5,
                     events={"llm_first_token": 3.55, "tts_first_audio": 3.8, "playback_start": 3.81})
    turn.commit_reason = "entity mode (digits, after a group)"
    medians = {"STT final": 270, "join wait": 240, "LLM 1st token": 50, "TTS 1st audio": 245, "queue->play": 10}
    assert explain(turn, medians) == "entity wait 2500 ms by design: entity mode (digits, after a group)"
    slow = TurnStats("hi", speech_end=1.0, final_ready=1.27, commit=1.5,
                     events={"llm_first_token": 1.95, "tts_first_audio": 2.2, "playback_start": 2.21})
    slow.slow_cause = "cold GPU (last nudge 3.2 s before)"
    assert "LLM 1st token" in explain(slow, medians) and "cold GPU" in explain(slow, medians)


def test_recognition_errors_are_not_cut_offs() -> None:
    said = "My name is spelled N E H A L."
    # the one-shot decode itself misheard the end: judge on its last word instead
    assert not is_cut_off(said, "My name is spelled N. E A L", "H A L", normalize, reference="My name is spelled N E A L")
    assert is_cut_off(said, "My name is spelled N.", "H A L", normalize, reference="My name is spelled N E A L")


def test_speculative_audio_waiting_for_the_commit_is_blamed_on_the_join_wait() -> None:
    turn = TurnStats("My account number is 0101", speech_end=1.0, final_ready=1.38, commit=3.6,
                     events={"llm_first_token": 1.5, "tts_first_audio": 1.75, "playback_start": 3.61})
    turn.commit_reason = "entity mode (digits, after a group)"
    medians = {"STT final": 370, "join wait": 820, "LLM 1st token": -700, "TTS 1st audio": 250, "queue->play": 480}
    assert explain(turn, medians).startswith("entity wait 2600 ms by design")


def test_entity_wait_is_not_blamed_on_synthesis() -> None:
    turn = TurnStats("The city is spelled K-A-R-A-C-H-I.", speech_end=10.0, final_ready=10.3, commit=12.2)
    turn.events = {"llm_first_token": 10.4, "tts_first_audio": 10.7, "playback_start": 12.21}
    turn.commit_reason = "entity mode (spelling, after a group)"
    medians = {"STT final": 300, "join wait": 500, "LLM 1st token": -100, "TTS 1st audio": 300, "queue->play": 10}
    cause = explain(turn, medians)
    assert cause.startswith("entity wait 2200 ms by design") and "GPU" not in cause
