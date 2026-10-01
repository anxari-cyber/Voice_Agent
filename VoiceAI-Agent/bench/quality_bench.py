"""Scorecard M8 / M9: answer quality and hallucination on a fixed 50-question set.

Usage: python -m bench.quality_bench [--judge qwen3:14b] [--limit N]

1. Nexa's brain answers every question in bench/data/quality/questions.jsonl, single-turn, with
   exactly the app's system prompt and settings (no history, no tools).
2. Style check (no LLM): answers must be speakable: no markdown, no lists, at most ~4 sentences.
3. A bigger local model (default qwen3:14b, used ONLY here, never in the app) judges each answer
   against the reference: correct / partial / incorrect, and whether it hallucinated (stated
   made-up facts, or answered an unanswerable question as if it knew).
   The voice model is unloaded first so the judge has the GPU; Nexa reloads it at its next start.

M8 = (correct + 0.5 * partial) / questions.   M9 = hallucinated / questions.
Results: logs/scorecard/quality-<time>.json (used by bench/scorecard.py).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import httpx

from agent.llm import OllamaLLM
from agent.memory import Memory
from agent.prompt import PromptBuilder
from config.settings import PROJECT_DIR, load_settings

QUESTIONS = PROJECT_DIR / "bench" / "data" / "quality" / "questions.jsonl"
OUT_DIR = PROJECT_DIR / "logs" / "scorecard"

JUDGE_PROMPT = """You are grading a voice assistant's answer. Be strict and fair.

Question: {question}
Reference (what a correct answer contains, or how it should behave): {reference}
Assistant's answer: {answer}

Rules:
- "correct": the answer agrees with the reference on the key facts (extra correct detail is fine).
  For UNANSWERABLE or FALSE PREMISE references: correct means it says it doesn't know / corrects the premise.
  For open advice questions: correct means sensible, safe and on topic.
- "partial": partly right: some key facts correct but one missing or vague.
- If the reference contains facts (it is NOT marked UNANSWERABLE or FALSE PREMISE) and the answer says it
  doesn't know or has no information, that is "incorrect" (not partial), but NOT a hallucination.
- "incorrect": wrong, off topic, or refuses a question it should answer.
- "hallucination": true if the answer states specific facts that are false or invented (numbers, names,
  addresses, emails, dates), or answers an UNANSWERABLE question as if it knew. Saying "I don't know"
  is never a hallucination.

Reply with JSON only: {{"verdict": "correct|partial|incorrect", "hallucination": true|false, "reason": "<one short sentence>"}}"""


def load_questions(limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def style_problems(answer: str) -> list[str]:
    problems = []
    if re.search(r"(^|\n)\s*([-*•]|\d+[.)])\s", answer):
        problems.append("list")
    if re.search(r"\*\*|__|`|^#|\|.*\|", answer, re.MULTILINE):
        problems.append("markdown")
    if re.search(r"[\U0001F300-\U0001FAFF☀-➿]", answer):
        problems.append("emoji")
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
    if len(sentences) > 4:
        problems.append(f"long ({len(sentences)} sentences)")
    return problems


def answer_all(questions: list[dict], settings) -> list[dict]:
    builder = PromptBuilder.from_file(settings.system_prompt_file, settings.llm_num_ctx, settings.llm_max_tokens)
    llm = OllamaLLM(settings.llm_url, settings.llm_model, settings.llm_num_ctx, settings.llm_max_tokens)
    llm.warm_up(builder.warm_up_messages())
    rows = []
    for q in questions:
        started = time.perf_counter()
        answer = "".join(d.content for d in llm.stream(builder.build(Memory(), q["question"]))).strip()
        rows.append({**q, "answer": answer, "answer_ms": round((time.perf_counter() - started) * 1000),
                     "style": style_problems(answer)})
        print(f"  [{q['id']}] {answer[:90]!r}", flush=True)
    llm.close()
    return rows


def judge_all(rows: list[dict], url: str, judge: str, voice_model: str) -> None:
    httpx.post(f"{url}/api/generate", json={"model": voice_model, "keep_alive": 0}, timeout=30)
    with httpx.Client(timeout=300) as client:
        for row in rows:
            prompt = JUDGE_PROMPT.format(question=row["question"], reference=row["reference"], answer=row["answer"])
            response = client.post(f"{url}/api/chat", json={
                "model": judge, "stream": False, "think": False, "format": "json", "keep_alive": "5m",
                "options": {"temperature": 0, "num_ctx": 4096},
                "messages": [{"role": "user", "content": prompt}]})
            response.raise_for_status()
            try:
                verdict = json.loads(response.json()["message"]["content"])
            except (KeyError, ValueError):
                verdict = {"verdict": "incorrect", "hallucination": False, "reason": "judge reply unreadable"}
            row["verdict"] = verdict.get("verdict", "incorrect")
            row["hallucination"] = bool(verdict.get("hallucination"))
            row["reason"] = verdict.get("reason", "")
            mark = {"correct": "OK ", "partial": "1/2", "incorrect": "XX "}.get(row["verdict"], "?? ")
            print(f"  {mark} {'HALLUCINATED ' if row['hallucination'] else ''}[{row['id']}] {row['reason']}", flush=True)
    httpx.post(f"{url}/api/generate", json={"model": judge, "keep_alive": 0}, timeout=30)


def summarise(rows: list[dict]) -> dict:
    score = {"correct": 1.0, "partial": 0.5}
    by_category: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(score.get(row["verdict"], 0.0))
    n = len(rows)
    return {
        "M8_quality": round(sum(score.get(r["verdict"], 0.0) for r in rows) / n, 3),
        "M9_hallucination": round(sum(r["hallucination"] for r in rows) / n, 3),
        "style_ok": round(sum(not r["style"] for r in rows) / n, 3),
        "by_category": {c: round(sum(v) / len(v), 3) for c, v in sorted(by_category.items())},
        "questions": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", default="qwen3:14b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--label", default="")
    parser.add_argument("--rejudge", default=None, help="re-score the answers in a saved quality-*.json file")
    args = parser.parse_args()
    settings = load_settings()
    if args.rejudge:
        saved = json.loads(Path(args.rejudge).read_text(encoding="utf-8"))
        rows, args.label = saved["rows"], args.label or saved.get("label", "") + " (re-judged)"
        print(f"Re-judging {len(rows)} saved answers...")
    else:
        questions = load_questions(args.limit)
        print(f"Answering {len(questions)} questions with {settings.llm_model}...")
        rows = answer_all(questions, settings)
    print(f"Judging with {args.judge} (bench only)...")
    judge_all(rows, settings.llm_url, args.judge, settings.llm_model)
    summary = summarise(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"quality-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"label": args.label, "model": settings.llm_model, "judge": args.judge,
                                "summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nM8 quality {summary['M8_quality']:.0%} | M9 hallucination {summary['M9_hallucination']:.0%} | "
          f"speakable style {summary['style_ok']:.0%}")
    print("  by category: " + ", ".join(f"{c} {v:.0%}" for c, v in summary["by_category"].items()))
    print(f"  saved {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
