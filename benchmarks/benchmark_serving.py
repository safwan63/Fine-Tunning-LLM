"""Concurrent serving benchmark: P50/P90/P95/P99 latency, TTFT, and throughput.

Designed to measure continuous batching and KV-cache prefix reuse benefits across
concurrency sweeps (e.g., --concurrency-levels 1,4,8,16,32).

Supports both:
  - FastAPI gateway (`/v1/extract`)
  - vLLM OpenAI-compatible server (`/v1/chat/completions`, with streaming TTFT)

Example:
    python benchmarks/benchmark_serving.py \
        --target api \
        --base-url http://localhost:8000 \
        --requests 40 \
        --concurrency-levels 1,4,8,16 \
        --output-json benchmarks/results/serving_bench.json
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

from api.app import _build_messages, _percentile


def load_prompts(eval_file: Path) -> list[dict[str, str]]:
    if eval_file.exists():
        rows = [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [{"text": r["input"], "today": r["today"]} for r in rows]
    return [
        {"text": "Hey can we grab coffee with Priya tomorrow at 3pm?", "today": "2026-07-01"},
        {"text": "Reminder: team sync next Monday 10am at the office.", "today": "2026-07-01"},
        {"text": "Don't forget dentist appointment next Tuesday at 11am at the clinic, with Anjali.", "today": "2026-07-01"},
    ]


def summarize_run(
    concurrency: int,
    total_wall_s: float,
    latencies_ms: list[float],
    ttfts_ms: list[float],
    completion_tokens: int,
    errors: int,
    valid_json_count: int,
) -> dict[str, Any]:
    total_reqs = len(latencies_ms) + errors
    sorted_lats = sorted(latencies_ms)
    sorted_ttfts = sorted(ttfts_ms)
    return {
        "concurrency": concurrency,
        "requests": total_reqs,
        "errors": errors,
        "error_rate_pct": round(100.0 * errors / total_reqs, 2) if total_reqs else 0.0,
        "valid_json_rate_pct": round(100.0 * valid_json_count / len(latencies_ms), 2) if latencies_ms else 0.0,
        "wall_time_s": round(total_wall_s, 3),
        "throughput_rps": round(len(latencies_ms) / max(total_wall_s, 1e-6), 2),
        "output_tokens_per_s": round(completion_tokens / max(total_wall_s, 1e-6), 2),
        "latency_ms": {
            "mean": round(sum(sorted_lats) / len(sorted_lats), 2) if sorted_lats else 0.0,
            "p50": _percentile(sorted_lats, 50),
            "p90": _percentile(sorted_lats, 90),
            "p95": _percentile(sorted_lats, 95),
            "p99": _percentile(sorted_lats, 99),
        },
        "ttft_ms": {
            "mean": round(sum(sorted_ttfts) / len(sorted_ttfts), 2) if sorted_ttfts else None,
            "p95": _percentile(sorted_ttfts, 95) if sorted_ttfts else None,
        },
    }


async def run_sweep_level(
    prompts: list[dict[str, str]],
    target: str,
    base_url: str,
    model: str,
    total_requests: int,
    concurrency: int,
    stream_ttft: bool,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    base_url = base_url.rstrip("/")
    latencies_ms: list[float] = []
    ttfts_ms: list[float] = []
    completion_tokens = 0
    errors = 0
    valid_json_count = 0

    limits = httpx.Limits(max_connections=max(32, concurrency * 2), max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=120.0, limits=limits) as client:
        # Single warmup call so CUDA graphs / KV caches are warm before timing
        warm = prompts[0]
        try:
            if target == "api":
                await client.post(f"{base_url}/v1/extract", json={"text": warm["text"], "today": warm["today"]})
            else:
                await client.post(
                    f"{base_url}/chat/completions",
                    json={"model": model, "messages": _build_messages(warm["text"], warm["today"]), "max_tokens": 128},
                )
        except Exception:
            pass

        async def _send(i: int) -> None:
            nonlocal completion_tokens, errors, valid_json_count
            item = prompts[i % len(prompts)]
            async with sem:
                t0 = time.perf_counter()
                try:
                    if target == "api":
                        resp = await client.post(
                            f"{base_url}/v1/extract",
                            json={"text": item["text"], "today": item["today"], "temperature": 0.0},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        latencies_ms.append(elapsed)
                        completion_tokens += int(data.get("completion_tokens") or 0)
                        valid_json_count += int(bool(data.get("valid_json")))
                    elif stream_ttft:
                        messages = _build_messages(item["text"], item["today"])
                        first_tok_ms: float | None = None
                        chunks: list[str] = []
                        async with client.stream(
                            "POST",
                            f"{base_url}/chat/completions",
                            json={
                                "model": model,
                                "messages": messages,
                                "temperature": 0.0,
                                "max_tokens": 160,
                                "stream": True,
                            },
                        ) as resp:
                            resp.raise_for_status()
                            async for line in resp.aiter_lines():
                                if not line.startswith("data: ") or line == "data: [DONE]":
                                    continue
                                payload = json.loads(line[6:])
                                delta = payload["choices"][0].get("delta", {}).get("content")
                                if delta:
                                    if first_tok_ms is None:
                                        first_tok_ms = (time.perf_counter() - t0) * 1000.0
                                    chunks.append(delta)
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        latencies_ms.append(elapsed)
                        if first_tok_ms is not None:
                            ttfts_ms.append(first_tok_ms)
                        raw = "".join(chunks).strip()
                        completion_tokens += max(1, len(raw.split()))
                        try:
                            json.loads(raw)
                            valid_json_count += 1
                        except json.JSONDecodeError:
                            pass
                    else:
                        messages = _build_messages(item["text"], item["today"])
                        resp = await client.post(
                            f"{base_url}/chat/completions",
                            json={"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 160},
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        latencies_ms.append(elapsed)
                        raw = data["choices"][0]["message"]["content"].strip()
                        usage = data.get("usage") or {}
                        completion_tokens += int(usage.get("completion_tokens") or max(1, len(raw.split())))
                        try:
                            json.loads(raw)
                            valid_json_count += 1
                        except json.JSONDecodeError:
                            pass
                except Exception:
                    errors += 1

        t_start = time.perf_counter()
        await asyncio.gather(*(_send(i) for i in range(total_requests)))
        total_wall_s = time.perf_counter() - t_start

    return summarize_run(concurrency, total_wall_s, latencies_ms, ttfts_ms, completion_tokens, errors, valid_json_count)


def print_table(results: list[dict[str, Any]]) -> None:
    print("\nServing Benchmark Results")
    print("-" * 104)
    print(
        f"{'Conc':>5} {'Reqs':>5} {'Err%':>6} {'Valid%':>7} {'RPS':>7} {'Tok/s':>8} "
        f"{'P50 ms':>9} {'P95 ms':>9} {'P99 ms':>9} {'TTFT P95':>10}"
    )
    print("-" * 104)
    for r in results:
        ttft_p95 = f"{r['ttft_ms']['p95']:.1f}" if r["ttft_ms"]["p95"] is not None else "n/a"
        print(
            f"{r['concurrency']:>5} {r['requests']:>5} {r['error_rate_pct']:>6.1f} "
            f"{r['valid_json_rate_pct']:>7.1f} {r['throughput_rps']:>7.2f} {r['output_tokens_per_s']:>8.1f} "
            f"{r['latency_ms']['p50']:>9.1f} {r['latency_ms']['p95']:>9.1f} {r['latency_ms']['p99']:>9.1f} "
            f"{ttft_p95:>10}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark P95 latency and throughput for vLLM / FastAPI.")
    parser.add_argument("--target", choices=["api", "openai"], default="api")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="sovereign-json-7b")
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval_cases.jsonl"))
    parser.add_argument("--requests", type=int, default=40, help="Requests per concurrency level.")
    parser.add_argument("--concurrency-levels", default="1,4,8,16", help="Comma-separated concurrency levels.")
    parser.add_argument("--stream-ttft", action="store_true", help="Measure streaming TTFT (openai target only).")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    prompts = load_prompts(args.eval_file)
    levels = [int(x.strip()) for x in args.concurrency_levels.split(",") if x.strip()]

    results: list[dict[str, Any]] = []
    for conc in levels:
        res = asyncio.run(
            run_sweep_level(
                prompts=prompts,
                target=args.target,
                base_url=args.base_url,
                model=args.model,
                total_requests=args.requests,
                concurrency=conc,
                stream_ttft=args.stream_ttft,
            )
        )
        results.append(res)

    print_table(results)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark report -> {args.output_json}")


if __name__ == "__main__":
    main()
