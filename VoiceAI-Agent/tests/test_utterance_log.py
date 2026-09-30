import numpy as np

from metrics.utterance_log import UtteranceLog


def test_off_by_default_saves_nothing(tmp_path) -> None:
    log = UtteranceLog(tmp_path / "u")
    assert log.save(np.ones(1600, dtype=np.float32), "hello") is None
    assert not (tmp_path / "u").exists()


def test_keeps_only_the_newest_recordings(tmp_path) -> None:
    log = UtteranceLog(tmp_path / "u", keep=3, enabled=True)
    for i in range(5):
        log.save(np.full(1600, 0.1, dtype=np.float32), f"sentence {i}", ignored="")
    records = log.records()
    assert [r["text"] for r in records] == ["sentence 2", "sentence 3", "sentence 4"]
    assert len(list((tmp_path / "u").glob("*.wav"))) == 3
    assert records[0]["seconds"] == 0.1
