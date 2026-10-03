"""Choose the speech recogniser by measuring it on your own voice (plan steps A1 + A2, A5).

Every enabled candidate in settings.stt_candidates_file decodes your recordings (folders made
by bench.record_commands; Kokoro-made folders are skipped unless --include-synthetic). For each:
- WER (metrics/wer.py normalisation), decode time p50 / p95, timestamps (needed for streaming);
- word confidence calibration: the log-probability of words it got right vs wrong. From that
  the thresholds for "please repeat" (A5: best split right/wrong) and for vocabulary correction
  (looser: catches 90% of the wrong words) are suggested.
The best = lowest WER among models with p95 decode <= settings.stt_max_decode_ms (and
timestamps). --apply writes it and the calibrated thresholds into .env (the model stays
switchable there: VOICEAI_STT_ONNX_MODEL / _DIR / VOICEAI_STT_QUANTIZATION).

Usage: python -m bench.stt_bakeoff [folders...] [--apply] [--include-synthetic]
"""

from __future__ import annotations

import argparse
import json
import time
import wave
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from config.settings import PROJECT_DIR, load_settings
from metrics.wer import normalize, word_errors

ROOT = Path("bench/data/commands")


def recordings(folders: list[str], include_synthetic: bool) -> list[dict]:
    chosen = [ROOT / f for f in folders] if folders else sorted(p for p in ROOT.iterdir() if p.is_dir())
    out = []
    for folder in chosen:
        manifest = folder / "manifest.jsonl"
        if not manifest.exists():
            continue
        records = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records[record["file"]] = record  # a re-recorded take: the last one wins
        for record in records.values():
            if not include_synthetic and str(record.get("mic", "")).lower().startswith("kokoro"):
                continue  # made by the TTS, not your voice
            with wave.open(str(folder / record["file"]), "rb") as file:
                audio = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16).astype(np.float32) / 32768
            out.append({**record, "folder": folder.name, "audio": audio})
    return out


def word_outcomes(reference: str, words: list[tuple[str, float]]) -> list[tuple[float, bool]]:
    """(log-probability, right?) for every recognised word, aligned on the reference."""
    ref = normalize(reference).split()
    hyp, lows = [], []
    for text, low in words:
        for token in normalize(text).split():
            hyp.append(token)
            lows.append(low)
    right = [False] * len(hyp)
    for block in SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            right[block.b + k] = True
    return list(zip(lows, right))


def thresholds(outcomes: list[tuple[float, bool]]) -> dict:
    """Suggested limits from data: A5 = best split of right vs wrong words (Youden's J);
    vocabulary = the limit that still catches 90% of the wrong words."""
    wrong = sorted(low for low, ok in outcomes if not ok)
    right = [low for low, ok in outcomes if ok]
    if not wrong or not right:
        return {"wrong_words": len(wrong), "right_words": len(right)}
    best, best_j = None, -1.0
    for limit in sorted({round(low, 2) for low, _ in outcomes}):
        tpr = sum(low < limit for low in wrong) / len(wrong)
        fpr = sum(low < limit for low in right) / len(right)
        if tpr - fpr > best_j:
            best, best_j = limit, tpr - fpr
    recall90 = wrong[min(len(wrong) - 1, int(0.9 * len(wrong)))] + 0.01
    return {"wrong_words": len(wrong), "right_words": len(right),
            "repeat_word_logprob": best, "split_quality_j": round(best_j, 2),
            "vocabulary_unsure_logprob": round(recall90, 2),
            "flags_right_words_at_repeat_limit": round(sum(low < best for low in right) / len(right), 3)}


def evaluate(candidate: dict, data: list[dict], models_dir: Path) -> dict:
    from voice.stt import ParakeetSTT, join_words

    started = time.perf_counter()
    engine = ParakeetSTT(models_dir / candidate["dir"], model=candidate["model"],
                         quantization=candidate.get("quantization", ""))
    load_s = time.perf_counter() - started
    errors = words_total = 0
    times, outcomes, samples = [], [], []
    timestamps = True
    for record in data:
        t0 = time.perf_counter()
        try:
            words = [(w.text, w.low) for w in engine.transcribe_words(record["audio"])]
        except Exception:  # noqa: BLE001 - a model without timestamps: text only, no streaming
            timestamps = False
            words = [(w, 0.0) for w in engine.transcribe(record["audio"]).split()]
        times.append((time.perf_counter() - t0) * 1000)
        text = join_words([w for w, _ in words])
        wer = word_errors(record["text"], text)
        errors += wer.errors
        words_total += wer.words
        outcomes += word_outcomes(record["text"], words)
        if wer.errors and len(samples) < 8:
            samples.append({"said": record["text"], "heard": text})
    return {"name": candidate["name"], "model": candidate["model"], "dir": candidate["dir"],
            "quantization": candidate.get("quantization", ""), "load_s": round(load_s, 1),
            "wer": round(errors / max(1, words_total), 4), "decode_ms_p50": round(float(np.percentile(times, 50))),
            "decode_ms_p95": round(float(np.percentile(times, 95))), "timestamps": timestamps,
            "confidence": thresholds(outcomes), "mistakes": samples}


def apply(best: dict) -> list[str]:
    """Write the chosen model and calibrated thresholds into .env (other lines are kept)."""
    values = {"VOICEAI_STT_ENGINE": "parakeet", "VOICEAI_STT_ONNX_MODEL": best["model"],
              "VOICEAI_STT_ONNX_DIR": best["dir"], "VOICEAI_STT_QUANTIZATION": best["quantization"]}
    for key in ("repeat_word_logprob", "vocabulary_unsure_logprob"):
        if best["confidence"].get(key) is not None:
            values[f"VOICEAI_{key.upper()}"] = str(best["confidence"][key])
    env = PROJECT_DIR / ".env"
    lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
    kept = [line for line in lines if line.split("=", 1)[0].strip() not in values]
    env.write_text("\n".join(kept + [f"{k}={v}" for k, v in values.items()]) + "\n", encoding="utf-8")
    return [f"{k}={v}" for k, v in values.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="*", help="recording folders in bench/data/commands (default: all)")
    parser.add_argument("--apply", action="store_true", help="write the winner + thresholds into .env")
    parser.add_argument("--include-synthetic", action="store_true", help="also use Kokoro-made recordings")
    parser.add_argument("--only", nargs="*", default=[], help="candidate names to run (default: all enabled)")
    args = parser.parse_args()
    settings = load_settings()
    data = recordings(args.folders, args.include_synthetic)
    if not data:
        raise SystemExit("No recordings of your voice yet. Record some first:\n"
                         "  python -m bench.record_commands --label airpods --questions iak")
    spec = json.loads(Path(settings.stt_candidates_file).read_text(encoding="utf-8"))
    candidates = [c for c in spec["candidates"] if (c["name"] in args.only if args.only else c.get("enabled", True))]
    print(f"{len(data)} recordings from {sorted({r['folder'] for r in data})}; {len(candidates)} candidates")
    results = []
    for candidate in candidates:
        print(f"  {candidate['name']}: loading / downloading...", flush=True)
        try:
            result = evaluate(candidate, data, Path(settings.models_dir))
        except Exception as error:  # noqa: BLE001 - one broken candidate must not stop the rest
            print(f"    failed: {error}")
            continue
        results.append(result)
        c = result["confidence"]
        print(f"    WER {result['wer']:.1%} | decode p50 {result['decode_ms_p50']} p95 {result['decode_ms_p95']} ms"
              f" | timestamps {result['timestamps']} | repeat limit {c.get('repeat_word_logprob')}"
              f" (J {c.get('split_quality_j')}), vocabulary limit {c.get('vocabulary_unsure_logprob')}", flush=True)
    usable = [r for r in results if r["timestamps"] and r["decode_ms_p95"] <= settings.stt_max_decode_ms]
    best = min(usable, key=lambda r: (r["wer"], r["decode_ms_p95"])) if usable else None
    report = {"recordings": len(data), "folders": sorted({r["folder"] for r in data}),
              "max_decode_ms": settings.stt_max_decode_ms, "results": results,
              "best": best["name"] if best else None,
              "current": settings.stt_onnx_model + ("-" + settings.stt_quantization if settings.stt_quantization else "")}
    out = Path("logs/scorecard")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"stt-bakeoff-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Best: {report['best']} (report: {path})")
    if args.apply and best:
        print("Written to .env: " + ", ".join(apply(best)))


if __name__ == "__main__":
    main()
