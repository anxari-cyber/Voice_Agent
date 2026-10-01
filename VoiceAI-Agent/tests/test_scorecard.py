from bench.scorecard import regressions, table


def test_regression_rules() -> None:
    before = {"M1_p50_ms": 612, "M4_cutoff_rate": 0.17, "M8_quality": 0.60, "M9_hallucination": 0.02}
    assert regressions({"M1_p50_ms": 660, "M4_cutoff_rate": 0.17, "M8_quality": 0.58, "M9_hallucination": 0.03}, before) == []
    flags = regressions({"M1_p50_ms": 700, "M4_cutoff_rate": 0.25, "M8_quality": 0.50, "M9_hallucination": 0.06}, before)
    assert len(flags) == 4 and all(f.startswith("❌") for f in flags)
    assert any("M1 latency p50" in f and "612 ms -> 700 ms" in f for f in flags)
    assert regressions({"M1_p50_ms": 700}, None) == []  # no reference yet


def test_table_marks_pending_metrics() -> None:
    text = table({"M1_p50_ms": 612, "M1_p95_ms": 725, "M8_quality": 0.9}, None)
    assert "| M1 | Turn latency p50 | 612 ms |" in text and "❌ target not met" in text  # 612 > 500
    assert "⏳ after barge-in (step 4)" in text and "| M8 | Answer quality (50 questions) | 90% |" in text
