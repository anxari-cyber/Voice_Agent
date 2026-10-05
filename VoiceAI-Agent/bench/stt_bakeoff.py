"""Choose the speech recogniser by measuring it on your own voice (plan steps A1 + A2, A5).

Every enabled candidate in settings.stt_candidates_file decodes your recordings (folders made
by bench.record_commands). For each candidate, per bandwidth group (narrowband = phone-call
8 kHz audio, wideband; voice/bandwidth.py, measured per take):
- WER (metrics/wer.py normalisation), decode time p50 / p95, timestamps (needed for streaming);
- word confidence calibration (log-probability of right vs wrong words) -> suggested limits
  for "please repeat" (A5) and vocabulary correction. Only from WIDEBAND takes: on phone-call
  audio the recogniser guesses, and limits learnt there are wrong for a decent mic.
Best = lowest WER (on your takes) among models with timestamps and p95 decode <=
settings.stt_max_decode_ms.

--apply writes the best model (and the wideband-calibrated limits, if any) into .env, only when
it is safe: real recordings only (a mic + host API in the manifest; nothing synthetic), and at
least two candidates that actually ran (otherwise it isn't a comparison).

Usage: python -m bench.stt_bakeoff [folders...] [--apply] [--include-synthetic] [--only NAME ...]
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
from voice.bandwidth import measure

ROOT = Path("bench/data/commands")


def is_real(record: dict) -> bool:
    """Recorded from a mic by bench.record_commands (synthetic sets have no mic / host API)."""
    mic, host = str(record.get("mic", "")), str(record.get("host_api", ""))
    return bool(mic) and host not in ("", "none") and not mic.lower().startswith("kokoro")


def recordings(folders: list[str], include_synthetic: bool, settings) -> list[dict]:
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
            real = is_real(record)
            if not real and not include_synthetic:
                continue
            with wave.open(str(folder / record["file"]), "rb") as file:
                audio = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16).astype(np.float32) / 32768
            band = record.get("bandwidth") or measure(audio, settings).as_dict()  # old takes: measure now
            out.append({**record, "folder": folder.name, "audio": audio, "real": real,
                        "band": "narrowband" if band.get("narrowband") else "wideband", "bandwidth": band})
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


def ensure_downloaded(candidate: dict, models_dir: Path) -> None:
    """onnx-asr treats an existing folder as offline, so a half-finished download never
    completes: fetch the missing files (resumable) from the model's Hugging Face repo first."""
    from huggingface_hub import snapshot_download
    from onnx_asr.resolver import model_repos

    model = candidate["model"]
    repo = model if "/" in model else model_repos.get(model)
    if repo is None:
        return  # a local-only model: nothing to download
    quantization = candidate.get("quantization", "")
    ignore = None if quantization else ["*int8*", "*fp16*"]  # full precision: skip quantized copies
    allow = ["*.json", "*.txt", "*.yaml", f"*{quantization}*"] if quantization else None
    snapshot_download(repo, local_dir=models_dir / candidate["dir"], allow_patterns=allow, ignore_patterns=ignore)


def evaluate(candidate: dict, data: list[dict], models_dir: Path) -> dict:
    from voice.stt import NoTimestamps, ParakeetSTT, join_words

    started = time.perf_counter()
    ensure_downloaded(candidate, models_dir)
    engine = ParakeetSTT(models_dir / candidate["dir"], model=candidate["model"],
                         quantization=candidate.get("quantization", ""),
                         recognize_options=candidate.get("recognize_options"))
    load_s = time.perf_counter() - started
    groups: dict[str, dict] = {}
    times, samples = [], []
    timestamps = True
    empty = 0  # takes it returned no text for (a broken model / wrong language shows up here)
    for record in data:
        t0 = time.perf_counter()
        try:
            words = [(w.text, w.low) for w in engine.transcribe_words(record["audio"])]
        except NoTimestamps:  # text only (e.g. Whisper): compare it, but it can't stream live
            timestamps = False
            words = [(w, 0.0) for w in engine.transcribe(record["audio"]).split()]
        times.append((time.perf_counter() - t0) * 1000)
        text = join_words([w for w, _ in words])
        empty += not text.strip()
        wer = word_errors(record["text"], text)
        group = groups.setdefault(record["band"], {"errors": 0, "words": 0, "takes": 0, "outcomes": []})
        group["errors"] += wer.errors
        group["words"] += wer.words
        group["takes"] += 1
        group["outcomes"] += word_outcomes(record["text"], words)
        if wer.errors and len(samples) < 8:
            samples.append({"said": record["text"], "heard": text, "band": record["band"]})
    errors = sum(g["errors"] for g in groups.values())
    words_total = sum(g["words"] for g in groups.values())
    by_band = {band: {"takes": g["takes"], "wer": round(g["errors"] / max(1, g["words"]), 4),
                      # a text-only model gives no word confidences: nothing to calibrate
                      "confidence": thresholds(g["outcomes"]) if timestamps else None}
               for band, g in groups.items()}
    return {"name": candidate["name"], "model": candidate["model"], "dir": candidate["dir"],
            "quantization": candidate.get("quantization", ""), "load_s": round(load_s, 1),
            "wer": round(errors / max(1, words_total), 4), "by_band": by_band,
            "decode_ms_p50": round(float(np.percentile(times, 50))),
            "decode_ms_p95": round(float(np.percentile(times, 95))), "timestamps": timestamps,
            "empty_takes": empty, "live_usable": timestamps,  # live streaming needs word timestamps
            # limits for A5 / vocabulary: wideband takes only (None when there are none)
            "confidence": (by_band.get("wideband") or {}).get("confidence"), "mistakes": samples}


def apply(best: dict) -> list[str]:
    """Write the chosen model (and wideband-calibrated limits) into .env (other lines kept)."""
    values = {"VOICEAI_STT_ENGINE": "parakeet", "VOICEAI_STT_ONNX_MODEL": best["model"],
              "VOICEAI_STT_ONNX_DIR": best["dir"], "VOICEAI_STT_QUANTIZATION": best["quantization"]}
    for key in ("repeat_word_logprob", "vocabulary_unsure_logprob"):
        if best["confidence"] and best["confidence"].get(key) is not None:
            values[f"VOICEAI_{key.upper()}"] = str(best["confidence"][key])
    env = PROJECT_DIR / ".env"
    lines = env.read_text(encoding="utf-8").splitlines() if env.exists() else []
    kept = [line for line in lines if line.split("=", 1)[0].strip() not in values]
    env.write_text("\n".join(kept + [f"{k}={v}" for k, v in values.items()]) + "\n", encoding="utf-8")
    return [f"{k}={v}" for k, v in values.items()]


def apply_refusal(data: list[dict], results: list[dict], best: dict | None, min_wideband: int) -> str:
    """Why --apply must not write anything, or "" when it is safe."""
    if any(not r["real"] for r in data):
        return "synthetic recordings are included (use only folders recorded with bench.record_commands)"
    wideband = sum(r["band"] == "wideband" for r in data)
    if wideband < min_wideband:
        return (f"only {wideband} wideband take(s), need {min_wideband}: phone-call quality (8 kHz) audio "
                "can't choose a model. Record with a wired/USB mic")
    if len(results) < 2:
        return f"only {len(results)} candidate(s) ran: that is not a comparison (need at least 2)"
    if best is None:
        return "no candidate has timestamps and a p95 decode under stt_max_decode_ms"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="*", help="recording folders in bench/data/commands (default: all)")
    parser.add_argument("--apply", action="store_true", help="write the winner (+ wideband limits) into .env")
    parser.add_argument("--include-synthetic", action="store_true", help="also use TTS-made sets (never with --apply)")
    parser.add_argument("--only", nargs="*", default=[], help="candidate names to run (default: all enabled)")
    args = parser.parse_args()
    settings = load_settings()
    data = recordings(args.folders, args.include_synthetic, settings)
    if not data:
        raise SystemExit("No recordings of your voice yet. Record some first:\n"
                         "  python -m bench.record_commands --questions iak")
    bands = {band: sum(r["band"] == band for r in data) for band in ("wideband", "narrowband")}
    print(f"{len(data)} recordings from {sorted({r['folder'] for r in data})}: "
          f"{bands['wideband']} wideband, {bands['narrowband']} narrowband (phone-call quality)")
    spec = json.loads(Path(settings.stt_candidates_file).read_text(encoding="utf-8"))
    candidates = [c for c in spec["candidates"] if (c["name"] in args.only if args.only else c.get("enabled", True))]
    results = []
    for candidate in candidates:
        print(f"  {candidate['name']}: loading / downloading...", flush=True)
        try:
            result = evaluate(candidate, data, Path(settings.models_dir))
        except Exception as error:  # noqa: BLE001 - one broken candidate must not stop the rest
            print(f"    failed: {error}")
            continue
        results.append(result)
        groups = " | ".join(f"{band} WER {g['wer']:.1%} ({g['takes']})" for band, g in result["by_band"].items())
        c = result["confidence"] or {}
        print(f"    {groups} | decode p50 {result['decode_ms_p50']} p95 {result['decode_ms_p95']} ms"
              f" | {'timestamps' if result['timestamps'] else 'TEXT ONLY (no timestamps: not usable live)'}"
              f" | empty {result['empty_takes']}/{len(data)} | wideband limits: repeat {c.get('repeat_word_logprob')},"
              f" vocabulary {c.get('vocabulary_unsure_logprob')}", flush=True)
    usable = [r for r in results if r["timestamps"] and r["decode_ms_p95"] <= settings.stt_max_decode_ms]
    best = min(usable, key=lambda r: (r["wer"], r["decode_ms_p95"])) if usable else None
    folder_bands = {}
    for record in data:
        entry = folder_bands.setdefault(record["folder"], {"takes": 0, "narrowband": 0, "high_share": []})
        entry["takes"] += 1
        entry["narrowband"] += record["band"] == "narrowband"
        if record["bandwidth"].get("high_share") is not None:
            entry["high_share"].append(record["bandwidth"]["high_share"])
    for entry in folder_bands.values():
        shares = entry.pop("high_share")
        entry["high_share_median"] = round(float(np.median(shares)), 5) if shares else None
    refusal = apply_refusal(data, results, best, settings.stt_bakeoff_min_wideband)
    report = {"recordings": len(data), "bands": bands, "bandwidth_by_folder": folder_bands,
              "bandwidth_rule": {"cutoff_hz": settings.bandwidth_cutoff_hz,
                                 "narrowband_share": settings.bandwidth_narrowband_share},
              "max_decode_ms": settings.stt_max_decode_ms, "results": results,
              "best": best["name"] if best else None, "apply_refused": refusal or None,
              "current": settings.stt_onnx_model + ("-" + settings.stt_quantization if settings.stt_quantization else "")}
    out = Path("logs/scorecard")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"stt-bakeoff-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"Best: {report['best']} (report: {path})")
    if bands["wideband"] == 0:
        print("No wideband takes: the A5 / vocabulary limits stay as they are (phone-call audio can't calibrate them).")
    if args.apply:
        if refusal:
            print(f"Not applied: {refusal}.")
        else:
            print("Written to .env: " + ", ".join(apply(best)))


if __name__ == "__main__":
    main()
