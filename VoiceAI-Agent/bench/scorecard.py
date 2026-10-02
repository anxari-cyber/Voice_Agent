"""The Nexa scorecard (nexa_strength_audit.md section 1): every metric, its target, and the
automatic regression check against the previous saved scorecard.

Usage: python -m bench.scorecard            show the latest results of every bench
       python -m bench.scorecard --save     ...and save them as the new reference (each checkpoint)

Inputs are the JSON files the benches write to logs/scorecard/:
  latency-normal-*.json, latency-pause-*.json   (bench.conversation_test [--pause-test])
  quality-*.json                                (bench.quality_bench)
Regression rules (plan 1b): latency p50 > 10% worse, WER > 1 point worse, quality > 5 points
worse, hallucination / cut-offs > 2 points worse -> flag. Rerun the bench once before believing
a flag: 20-30 samples are noisy.
"""

from __future__ import annotations

import argparse
import json
import time

from config.settings import PROJECT_DIR

DIR = PROJECT_DIR / "logs" / "scorecard"
HISTORY = DIR / "history.jsonl"
SNAPSHOT_KEYS = ("M1_p50_ms", "M1_p95_ms", "M1_p99_ms", "M4_entity_cutoff_rate", "entity_p50_ms", "M4_cutoff_rate", "M8_quality", "M9_hallucination", "M3_wer")


def latest(pattern: str, where=lambda data: True) -> tuple[dict | None, str]:
    for path in sorted(DIR.glob(pattern), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        if where(data):
            return data, path.name
    return None, ""


def collect() -> dict:
    normal, normal_file = latest("latency-normal-*.json")
    pause, pause_file = latest("latency-pause-*.json", lambda d: d.get("pause_ms") == 800)
    quality, quality_file = latest("quality-*.json")
    entity, entity_file = latest("latency-entity-*.json")
    snap: dict = {"time": time.strftime("%Y-%m-%d %H:%M"),
                  "sources": [f for f in (normal_file, pause_file, entity_file, quality_file) if f]}
    if normal:
        snap.update(M1_p50_ms=normal["M1_p50_ms"], M1_p95_ms=normal["M1_p95_ms"],
                    cache_hit_rate=normal.get("cache_hit_rate"), slow_first_tokens=normal.get("slow_first_tokens"),
                    normal_cutoffs=normal["M4_cutoff_rate"], M1_p99_ms=normal.get("M1_p99_ms"),
                    distribution_ms=normal.get("distribution_ms"), normal_turns=normal.get("turns"))
    if entity:
        snap.update(M4_entity_cutoff_rate=entity["M4_cutoff_rate"], entity_p50_ms=entity["M1_p50_ms"],
                    entity_stt_lost_rate=entity.get("stt_lost_rate"))
    if pause:
        snap["M4_cutoff_rate"] = pause["M4_cutoff_rate"]
    if quality:
        snap.update(M8_quality=quality["summary"]["M8_quality"], M9_hallucination=quality["summary"]["M9_hallucination"],
                    style_ok=quality["summary"]["style_ok"], quality_by_category=quality["summary"]["by_category"])
    return snap


def previous() -> dict | None:
    if not HISTORY.exists():
        return None
    lines = [line for line in HISTORY.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(lines[-1]) if lines else None


def regressions(now: dict, before: dict | None) -> list[str]:
    if not before:
        return []
    flags = []

    def worse(key: str, limit: float, relative: bool, label: str, unit: str = "") -> None:
        if now.get(key) is None or before.get(key) is None:
            return
        a, b = before[key], now[key]
        delta = (b - a) / a if relative and a else b - a
        if delta > limit:
            shown = f"{a}{unit} -> {b}{unit}"
            flags.append(f"❌ {label} got worse: {shown} (limit {'+' if relative else ''}{limit:.0%})")

    worse("M1_p50_ms", 0.10, True, "M1 latency p50", " ms")
    worse("M3_wer", 0.01, False, "M3 WER")
    if now.get("M8_quality") is not None and before.get("M8_quality") is not None \
            and before["M8_quality"] - now["M8_quality"] > 0.05:
        flags.append(f"❌ M8 answer quality got worse: {before['M8_quality']:.0%} -> {now['M8_quality']:.0%} (limit 5 points)")
    worse("M9_hallucination", 0.02, False, "M9 hallucination rate")
    worse("M4_cutoff_rate", 0.02, False, "M4 cut-off rate")
    worse("M4_entity_cutoff_rate", 0.02, False, "M4 entity cut-off rate")
    return flags


def fmt(value, kind: str) -> str:
    if value is None:
        return "—"
    return f"{value:.0%}" if kind == "%" else f"{value:.0f} ms" if kind == "ms" else str(value)


def table(now: dict, before: dict | None) -> str:
    rows = [
        ("M1", "Turn latency p50", now.get("M1_p50_ms"), "ms", "< 500 ms", lambda v: v < 500),
        ("M1", "Turn latency p95", now.get("M1_p95_ms"), "ms", "< 800 ms", lambda v: v < 800),
        ("M1", "Turn latency p99", now.get("M1_p99_ms"), "ms", "< 1200 ms", lambda v: v < 1200),
        ("M2", "Perceived latency (filler)", None, "ms", "~250-300 ms", None),
        ("M3", "WER, your voice", now.get("M3_wer"), "%", "< 5%", lambda v: v < 0.05),
        ("M4", "Cut-offs (800 ms mid-sentence pause)", now.get("M4_cutoff_rate"), "%", "< 2%", lambda v: v < 0.02),
        ("M4", "Cut-offs while dictating (entity mode)", now.get("M4_entity_cutoff_rate"), "%", "< 2%", lambda v: v < 0.02),
        ("M4", "Dictated words lost by streaming STT (info)", now.get("entity_stt_lost_rate"), "%", "0%", lambda v: v == 0),
        ("M5", "Barge-in stop time", None, "ms", "< 150 ms", None),
        ("M6", "False interruptions (speakers, 5 min)", None, "", "0", None),
        ("M7", "Barge-in recovery", None, "%", "> 90%", None),
        ("M8", "Answer quality (50 questions)", now.get("M8_quality"), "%", "> 85%", lambda v: v > 0.85),
        ("M9", "Hallucination rate", now.get("M9_hallucination"), "%", "< 2%", lambda v: v < 0.02),
        ("M10", "Voice naturalness (your rating)", None, "", "≥ 4.0", None),
        ("M11", "2 h soak, crashes", None, "", "0", None),
    ]
    pending = {"M2": "after fillers (step 6)", "M3": "needs your recordings", "M5": "after barge-in (step 4)",
               "M6": "after echo cancellation + barge-in (steps 3-4)", "M7": "after barge-in (step 4)",
               "M10": "needs your rating", "M11": "soak test (step 10)"}
    keys = {"M1": "M1_p50_ms", "M3": "M3_wer", "M4": "M4_cutoff_rate", "M8": "M8_quality", "M9": "M9_hallucination"}
    lines = ["| # | Metric | Now | Previous | Target | Status |", "|---|---|---|---|---|---|"]
    for metric, name, value, kind, target, ok in rows:
        key = ("M1_p95_ms" if name.endswith("p95") else "M1_p99_ms" if name.endswith("p99")
               else "M4_entity_cutoff_rate" if "entity" in name
               else "entity_stt_lost_rate" if "streaming STT" in name else keys.get(metric))
        prev = before.get(key) if before and key else None
        if value is None:
            status = f"⏳ {pending.get(metric, 'not measured')}"
        else:
            status = "✅" if ok(value) else "❌ target not met"
        lines.append(f"| {metric} | {name} | {fmt(value, kind)} | {fmt(prev, kind)} | {target} | {status} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="save as the reference for the next comparison")
    args = parser.parse_args()
    now, before = collect(), previous()
    report = [f"Nexa scorecard, {now['time']} (sources: {', '.join(now['sources']) or 'none yet'})", "",
              table(now, before), ""]
    if now.get("quality_by_category"):
        report.append("Answer quality by category: " + ", ".join(f"{c} {v:.0%}" for c, v in now["quality_by_category"].items()))
    if now.get("distribution_ms"):
        d = now["distribution_ms"]
        report.append(f"Turn latency distribution ({now.get('normal_turns')} turns): "
                      + "  ".join(f"{k} {v}" for k, v in d.items()) + " ms")
    flags = regressions(now, before)
    report.append("\nRegression check: " + ("\n  ".join(["", *flags]) if flags else
                                            ("✅ nothing got worse" if before else "first scorecard (no reference yet)")))
    text = "\n".join(report)
    print(text)
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "latest.md").write_text(text + "\n", encoding="utf-8")
    if args.save:
        with HISTORY.open("a", encoding="utf-8") as file:
            file.write(json.dumps({k: now.get(k) for k in ("time", *SNAPSHOT_KEYS)}) + "\n")
        print(f"\nSaved as the reference ({HISTORY.relative_to(PROJECT_DIR)}).")


if __name__ == "__main__":
    main()
