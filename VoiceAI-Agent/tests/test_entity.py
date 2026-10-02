import json
from pathlib import Path

import pytest

from pipeline.entity import EntityState, analyse
from pipeline.orchestrator import AudioFrontEnd, _Pending


@pytest.mark.parametrize("text, kind, trailing", [
    ("My number is zero three zero zero", "digits", True),
    ("My number is 0300", "digits", True),
    ("0300 299", "digits", True),
    ("two nine nine two four six nine", "digits", True),
    ("double one two three four five", "digits", True),
    ("My email is nehal dot ansari at", "email", True),
    ("My name is spelled N E H", "spelling", True),
    ("House number 12, street 4,", "address", True),
    ("R-510/15, Federal B Area", "digits", False),
    ("My account number is", "digits", True),
])
def test_entities_are_detected(text: str, kind: str, trailing: bool) -> None:
    state = analyse(text)
    assert (state.kind, state.trailing) == (kind, trailing)


@pytest.mark.parametrize("text", [
    "My number is 0300 299 2469.",  # 11 digits: a full Pakistani mobile number
    "plus nine two three zero zero two nine nine two four six nine",
    "nehal dot ansari at gmail dot com.",
    "nehal.ansari@gmail.com",
])
def test_complete_entities_are_recognised(text: str) -> None:
    assert analyse(text).complete


def test_normal_commands_never_enter_entity_mode() -> None:
    manifest = Path("bench/data/commands/synthetic/manifest.jsonl")
    texts = [json.loads(line)["text"] for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts += ["Idara Al-Khair was founded in 1987.", "What is seventeen times six?",
              "The version should be 3.5, not 3.4.", "Set a reminder for 10.30 tomorrow morning.",
              "Rename the variable user name to account name."]
    assert [t for t in texts if analyse(t).kind] == []


def test_context_from_nexas_question() -> None:
    assert analyse("It's 4521.").kind is None
    assert analyse("It's 4521.", "Sure, what is your account number?").kind == "context"
    assert analyse("Yes.", "Thanks, that's done.").kind is None  # a statement, not a question


def frontend() -> AudioFrontEnd:
    return AudioFrontEnd(source=None, vad=None, stt=None, join_window_ms=500, max_wait_ms=1600,
                         entity_wait_ms=1200, entity_max_ms=1800)


def test_wait_times() -> None:
    f = frontend()
    normal = _Pending("What is the capital?", 0, 0, complete=True)
    unfinished = _Pending("Show me the", 0, 0, complete=False)
    assert f._wait_for(normal) == 0.5 and f._wait_for(unfinished) == 1.6
    # entity mode overrides Smart Turn, even when it said "complete"
    group = _Pending("My number is 0300", 0, 0, complete=True, entity=EntityState("digits", True, False))
    address = _Pending("House 12, Gulshan, Karachi.", 0, 0, complete=True, entity=EntityState("address", False))
    done = _Pending("... 2469.", 0, 0, complete=True, entity=EntityState("digits", False, True))
    assert f._wait_for(group) == 1.8 and f._wait_for(address) == 1.2 and f._wait_for(done) == 0.5


def test_field_being_given_and_pause_breaks_open_entity_mode() -> None:
    assert analyse("Call plus 92.").kind == "digits"
    assert analyse("Send it to info. At IAC.").kind == "email"
    assert analyse("The address is Sarah underscore Khan.").kind == "email"
    assert analyse("My email is nehal dot ansari").kind == "email"
    assert analyse("The address is house number 12.").kind == "address"
    assert analyse("My account number is").trailing


def test_ordinary_at_phrases_stay_normal() -> None:
    for text in ("Look at this.", "Meet me at noon.", "I am at home.", "What is your name?",
                 "Is my email private?", "What is the address of Idara Al-Khair?"):
        assert analyse(text).kind is None, text


def test_email_name_part_alone_is_not_complete() -> None:
    assert not analyse("My email is nahul.insari.").complete
    assert analyse("My email is nehal.ansari at gmail.com").complete
    assert analyse("Email me at contact at khairlabs dot org.").complete


def test_glued_spelled_letters_keep_the_turn_open() -> None:
    state = analyse("The city is spelled KA.")
    assert state.kind == "spelling" and state.trailing
    assert analyse("My name is spelled").kind == "spelling"


@pytest.mark.parametrize("text", [
    "Send it to info at iak dot ngo.", "Write to Ahmed at Outlook.com.", "My CNIC is 42101-1234567-1",
    "The pin code is 19.87", "My OTP is 123 456",
])
def test_more_entities_look_complete(text: str) -> None:
    assert analyse(text).complete, text


@pytest.mark.parametrize("text", ["My CNIC is 42101-1234567", "The pin code is 19.", "Write to Ahmed. At Outlook.",
                                  "My OTP is 123"])
def test_partial_entities_stay_open(text: str) -> None:
    state = analyse(text)
    assert state.kind and not state.complete, text
