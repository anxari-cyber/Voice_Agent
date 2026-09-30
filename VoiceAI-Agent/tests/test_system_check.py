import pytest

from metrics import system_check


def test_memory_warning_only_when_commit_headroom_is_short(monkeypatch) -> None:
    monkeypatch.setattr(system_check, "memory_gb", lambda: {"commit_limit": 38.2, "commit_free": 5.7, "ram_free": 13})
    warning = system_check.memory_warning(6.0)
    assert warning and "5.7 GB of 38.2 GB" in warning
    monkeypatch.setattr(system_check, "memory_gb", lambda: {"commit_limit": 48, "commit_free": 12, "ram_free": 13})
    assert system_check.memory_warning(6.0) is None


def test_preflight_stops_with_a_clear_message(monkeypatch) -> None:
    monkeypatch.setattr(system_check, "memory_gb", lambda: {"commit_limit": 38.2, "commit_free": 2.0, "ram_free": 1})
    with pytest.raises(SystemExit, match="Low memory"):
        system_check.preflight()


def test_unload_other_models_keeps_the_voice_model(monkeypatch) -> None:
    posted = []

    class Response:
        def json(self):
            return {"models": [{"name": "qwen3:4b-instruct-2507-q4_K_M"}, {"name": "qwen3:14b"}, {"name": "gemma3:4b"}]}

    monkeypatch.setattr(system_check.httpx, "get", lambda url, timeout: Response())
    monkeypatch.setattr(system_check.httpx, "post", lambda url, json, timeout: posted.append(json))
    unloaded = system_check.unload_other_models("http://ollama.test", keep="qwen3:4b-instruct-2507-q4_K_M")
    assert unloaded == ["qwen3:14b", "gemma3:4b"]
    assert posted == [{"model": "qwen3:14b", "keep_alive": 0}, {"model": "gemma3:4b", "keep_alive": 0}]
