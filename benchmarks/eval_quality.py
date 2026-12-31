"""Quality evaluation comparing fine-tuning vs prompting (zero-shot & few-shot).

Measures across `data/eval_cases.jsonl`:
  - JSON validity rate
  - Schema correctness rate
  - Exact match rate
  - Per-field accuracy (event_name, date, time, location, people)
  - Failure-mode breakdown (prose_wrapped, invalid_json, schema_mismatch, wrong_field)

Works against:
  - Our FastAPI gateway (`--target api --base-url http://localhost:8000`)
  - Any OpenAI-compatible server like vLLM (`--target openai --base-url http://localhost:8001/v1 --model ...`)

Example:
    python benchmarks/eval_quality.py \
        --target openai \
        --base-url http://localhost:8001/v1 \
        --model Qwen/Qwen2.5-7B-Instruct \
        --prompt-mode few_shot \
        --label "Base (Few-Shot)"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.app import _build_messages, _parse_event_output

REQUIRED_KEYS = ["event_name", "date", "time", "location", "people"]


def load_eval_cases(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def score_prediction(raw: str, expected: dict[str, Any]) -> dict[str, Any]:
    event, valid_json, schema_valid, err = _parse_event_output(raw)
    if not valid_json:
        has_brace = "{" in raw and "}" in raw
        return {
            "valid_json": False,
            "schema_valid": False,
            "exact_match": False,
            "field_hits": {k: False for k in REQUIRED_KEYS},
            "failure_type": "prose_wrapped" if has_brace else "invalid_json",
            "error": err,
        }
    if not schema_valid or event is None:
        return {
            "valid_json": True,
            "schema_valid": False,
            "exact_match": False,
            "field_hits": {k: False for k in REQUIRED_KEYS},
            "failure_type": "schema_mismatch",
            "error": err,
        }

    parsed = event.model_dump()
    field_hits = {k: parsed.get(k) == expected.get(k) for k in REQUIRED_KEYS}
    exact = all(field_hits.values())
    return {
        "valid_json": True,
        "schema_valid": True,
        "exact_match": exact,
        "field_hits": field_hits,
        "failure_type": None if exact else "wrong_field",
        "error": None,
    }


def aggregate_scores(label: str, scores: list[dict[str, Any]], latencies_ms: list[float]) -> dict[str, Any]:
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot aggregate empty evaluation results.")
    sorted_lats = sorted(latencies_ms)
    p95_idx = min(n - 1, int(round(0.95 * (n - 1))))

    failure_counts: dict[str, int] = {}
    for s in scores:
        ft = s["failure_type"]
        if ft:
            failure_counts[ft] = failure_counts.get(ft, 0) + 1

    return {
        "label": label,
        "n": n,
        "json_valid": sum(s["valid_json"] for s in scores),
        "schema_valid": sum(s["schema_valid"] for s in scores),
        "exact_match": sum(s["exact_match"] for s in scores),
        "json_valid_pct": round(100.0 * sum(s["valid_json"] for s in scores) / n, 1),
        "schema_valid_pct": round(100.0 * sum(s["schema_valid"] for s in scores) / n, 1),
        "exact_match_pct": round(100.0 * sum(s["exact_match"] for s in scores) / n, 1),
        "field_accuracy_pct": {
            k: round(100.0 * sum(s["field_hits"][k] for s in scores) / n, 1)
            for k in REQUIRED_KEYS
        },
        "failure_counts": failure_counts,
        "latency_mean_ms": round(sum(sorted_lats) / n, 2),
        "latency_p95_ms": round(sorted_lats[p95_idx], 2),
    }


async def run_eval(
    cases: list[dict[str, Any]],
    target: str,
    base_url: str,
    model: str,
    prompt_mode: str,
    label: str,
    concurrency: int = 4,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    base_url = base_url.rstrip("/")

    async with httpx.AsyncClient(timeout=60.0) as client:
        async def _eval_one(tc: dict[str, Any]) -> tuple[dict[str, Any], float]:
            async with sem:
                t0 = time.perf_counter()
                if target == "api":
                    resp = await client.post(
                        f"{base_url}/v1/extract",
                        json={
                            "text": tc["input"],
                            "today": tc["today"],
                            "temperature": 0.0,
                            "prompt_mode": prompt_mode,
                        },
                    )
                    resp.raise_for_status()
                    raw = resp.json()["raw_output"]
                else:
                    messages = _build_messages(tc["input"], tc["today"], prompt_mode=prompt_mode)
                    resp = await client.post(
                        f"{base_url}/chat/completions",
                        json={
                            "model": model,
                            "messages": messages,
                            "temperature": 0.0,
                            "max_tokens": 160,
                        },
                    )
                    resp.raise_for_status()
                    raw = resp.json()["choices"][0]["message"]["content"]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return score_prediction(raw, tc["expected"]), elapsed_ms

        pairs = await asyncio.gather(*(_eval_one(tc) for tc in cases))

    scores = [p[0] for p in pairs]
    latencies = [p[1] for p in pairs]
    return aggregate_scores(label, scores, latencies)


def print_report(summary: dict[str, Any]) -> None:
    print(f"\n=== Quality Evaluation: {summary['label']} (n={summary['n']}) ===")
    print(f"  JSON valid:      {summary['json_valid']}/{summary['n']} ({summary['json_valid_pct']}%)")
    print(f"  Schema valid:    {summary['schema_valid']}/{summary['n']} ({summary['schema_valid_pct']}%)")
    print(f"  Exact match:     {summary['exact_match']}/{summary['n']} ({summary['exact_match_pct']}%)")
    print(f"  Mean / P95 lat:  {summary['latency_mean_ms']} ms / {summary['latency_p95_ms']} ms")
    print("  Per-field acc:   " + ", ".join(f"{k}={v}%" for k, v in summary["field_accuracy_pct"].items()))
    if summary["failure_counts"]:
        print("  Failure modes:   " + ", ".join(f"{k}={v}" for k, v in summary["failure_counts"].items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate JSON extraction quality (zero-shot, few-shot, fine-tuned).")
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval_cases.jsonl"))
    parser.add_argument("--target", choices=["api", "openai"], default="api")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="sovereign-json-7b")
    parser.add_argument("--prompt-mode", choices=["zero_shot", "few_shot"], default="zero_shot")
    parser.add_argument("--label", default="SFT + QLoRA + DPO")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    cases = load_eval_cases(args.eval_file)
    summary = asyncio.run(
        run_eval(
            cases=cases,
            target=args.target,
            base_url=args.base_url,
            model=args.model,
            prompt_mode=args.prompt_mode,
            label=args.label,
            concurrency=args.concurrency,
        )
    )
    print_report(summary)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.output_json}")


if __name__ == "__main__":
    main()
