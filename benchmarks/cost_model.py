"""Unit-economics cost model: Self-hosted Sovereign GPU (vLLM) vs Commercial LLM APIs.

Computes cost per 1,000 requests, cost per 1M total tokens, monthly spend, and
break-even request volume for configurable workloads (using reference/illustrative
cloud GPU and API pricing — override with your actual contract rates and measured
throughput from `benchmarks/benchmark_serving.py`).

Example:
    python benchmarks/cost_model.py \
        --monthly-requests 1000000 \
        --prompt-tokens 140 \
        --completion-tokens 45 \
        --gpu L4-24GB
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

HOURS_PER_MONTH = 730.0


@dataclass(frozen=True)
class GPUProfile:
    name: str
    hourly_usd: float
    est_output_tok_per_s: float  # Replace with measured value from benchmark_serving.py


@dataclass(frozen=True)
class APIProfile:
    name: str
    input_usd_per_1m: float
    output_usd_per_1m: float


# Illustrative on-demand cloud reference pricing (override via CLI flags for exact quotes)
GPU_PROFILES: dict[str, GPUProfile] = {
    "T4-16GB": GPUProfile("T4-16GB (4-bit)", hourly_usd=0.35, est_output_tok_per_s=45.0),
    "L4-24GB": GPUProfile("L4-24GB (AWQ/FP8)", hourly_usd=0.80, est_output_tok_per_s=280.0),
    "A10G-24GB": GPUProfile("A10G-24GB (AWQ/FP8)", hourly_usd=1.00, est_output_tok_per_s=310.0),
    "A100-80GB": GPUProfile("A100-80GB (BF16/FP8)", hourly_usd=2.10, est_output_tok_per_s=950.0),
    "H100-80GB": GPUProfile("H100-80GB (FP8)", hourly_usd=3.50, est_output_tok_per_s=1800.0),
}

API_PROFILES: list[APIProfile] = [
    APIProfile("GPT-4o-mini (ref)", input_usd_per_1m=0.15, output_usd_per_1m=0.60),
    APIProfile("GPT-4o (ref)", input_usd_per_1m=2.50, output_usd_per_1m=10.00),
    APIProfile("Claude Sonnet (ref)", input_usd_per_1m=3.00, output_usd_per_1m=15.00),
]


def compute_self_hosted_cost(
    gpu: GPUProfile,
    monthly_requests: int,
    prompt_tokens: int,
    completion_tokens: int,
    utilization: float = 0.65,
    always_on: bool = True,
) -> dict[str, float | int | str]:
    """Calculate monthly and per-unit cost for self-hosted vLLM on dedicated GPUs."""
    total_output_tokens = monthly_requests * completion_tokens
    total_tokens = monthly_requests * (prompt_tokens + completion_tokens)
    effective_tok_s = max(gpu.est_output_tok_per_s * utilization, 1e-6)

    seconds_needed = total_output_tokens / effective_tok_s
    gpu_hours_needed = seconds_needed / 3600.0

    if always_on:
        replicas = max(1, math.ceil(round(gpu_hours_needed / HOURS_PER_MONTH, 9)))
        billed_hours = replicas * HOURS_PER_MONTH
    else:
        replicas = 1
        billed_hours = gpu_hours_needed

    monthly_usd = billed_hours * gpu.hourly_usd
    cost_per_1k_req = (monthly_usd / monthly_requests) * 1000.0 if monthly_requests else 0.0
    cost_per_1m_tok = (monthly_usd / total_tokens) * 1_000_000.0 if total_tokens else 0.0

    return {
        "option": f"Self-hosted {gpu.name}",
        "replicas": replicas,
        "monthly_usd": round(monthly_usd, 2),
        "cost_per_1k_req_usd": round(cost_per_1k_req, 5),
        "cost_per_1m_tokens_usd": round(cost_per_1m_tok, 4),
        "capacity_reqs_per_month": int((effective_tok_s * 3600.0 * HOURS_PER_MONTH * replicas) / max(completion_tokens, 1)),
    }


def compute_api_cost(
    api: APIProfile,
    monthly_requests: int,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict[str, float | str]:
    input_cost = (monthly_requests * prompt_tokens / 1_000_000.0) * api.input_usd_per_1m
    output_cost = (monthly_requests * completion_tokens / 1_000_000.0) * api.output_usd_per_1m
    monthly_usd = input_cost + output_cost
    total_tokens = monthly_requests * (prompt_tokens + completion_tokens)
    return {
        "option": api.name,
        "monthly_usd": round(monthly_usd, 2),
        "cost_per_1k_req_usd": round((monthly_usd / monthly_requests) * 1000.0, 5) if monthly_requests else 0.0,
        "cost_per_1m_tokens_usd": round((monthly_usd / total_tokens) * 1_000_000.0, 4) if total_tokens else 0.0,
    }


def break_even_requests_per_month(
    gpu_monthly_fixed_usd: float,
    api: APIProfile,
    prompt_tokens: int,
    completion_tokens: int,
) -> int:
    cost_per_req = (
        (prompt_tokens / 1_000_000.0) * api.input_usd_per_1m
        + (completion_tokens / 1_000_000.0) * api.output_usd_per_1m
    )
    if cost_per_req <= 0:
        return 0
    return math.ceil(round(gpu_monthly_fixed_usd / cost_per_req, 9))


def main() -> None:
    parser = argparse.ArgumentParser(description="Model self-hosted GPU vs API LLM inference cost.")
    parser.add_argument("--monthly-requests", type=int, default=1_000_000)
    parser.add_argument("--prompt-tokens", type=int, default=140)
    parser.add_argument("--completion-tokens", type=int, default=45)
    parser.add_argument("--gpu", choices=list(GPU_PROFILES.keys()), default="L4-24GB")
    parser.add_argument("--gpu-hourly-usd", type=float, default=None, help="Override reference hourly GPU cost.")
    parser.add_argument("--measured-tok-per-s", type=float, default=None, help="Plug in measured output tok/s.")
    parser.add_argument("--utilization", type=float, default=0.65, help="Target sustained GPU utilization (0-1).")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    base_gpu = GPU_PROFILES[args.gpu]
    gpu = GPUProfile(
        name=base_gpu.name,
        hourly_usd=args.gpu_hourly_usd if args.gpu_hourly_usd is not None else base_gpu.hourly_usd,
        est_output_tok_per_s=(
            args.measured_tok_per_s if args.measured_tok_per_s is not None else base_gpu.est_output_tok_per_s
        ),
    )

    self_hosted = compute_self_hosted_cost(
        gpu=gpu,
        monthly_requests=args.monthly_requests,
        prompt_tokens=args.prompt_tokens,
        completion_tokens=args.completion_tokens,
        utilization=args.utilization,
        always_on=True,
    )
    api_rows = [
        compute_api_cost(api, args.monthly_requests, args.prompt_tokens, args.completion_tokens)
        for api in API_PROFILES
    ]
    break_evens = {
        api.name: break_even_requests_per_month(
            gpu_monthly_fixed_usd=gpu.hourly_usd * HOURS_PER_MONTH,
            api=api,
            prompt_tokens=args.prompt_tokens,
            completion_tokens=args.completion_tokens,
        )
        for api in API_PROFILES
    }

    print(
        f"\nCost Model (ILLUSTRATIVE reference rates — {args.monthly_requests:,} req/mo, "
        f"{args.prompt_tokens} prompt + {args.completion_tokens} completion tok/req)"
    )
    print("-" * 82)
    print(f"{'Option':<30} {'Monthly USD':>13} {'$/1K req':>12} {'$/1M tok':>12} {'Notes':>12}")
    print("-" * 82)
    print(
        f"{self_hosted['option']:<30} ${self_hosted['monthly_usd']:>12,.2f} "
        f"${self_hosted['cost_per_1k_req_usd']:>11.5f} ${self_hosted['cost_per_1m_tokens_usd']:>11.4f} "
        f"{self_hosted['replicas']} GPU(s)"
    )
    for row in api_rows:
        print(
            f"{row['option']:<30} ${row['monthly_usd']:>12,.2f} "
            f"${row['cost_per_1k_req_usd']:>11.5f} ${row['cost_per_1m_tokens_usd']:>11.4f} {'API':>12}"
        )

    print("\nBreak-even monthly volume vs 1 always-on GPU:")
    for name, vol in break_evens.items():
        print(f"  - vs {name:<22}: {vol:>12,} requests/month")

    if args.output_json:
        payload = {
            "assumptions": {
                "monthly_requests": args.monthly_requests,
                "prompt_tokens": args.prompt_tokens,
                "completion_tokens": args.completion_tokens,
                "utilization": args.utilization,
                "gpu_hourly_usd": gpu.hourly_usd,
                "output_tok_per_s": gpu.est_output_tok_per_s,
                "pricing_note": "Illustrative reference rates; replace with live quotes and measured throughput.",
            },
            "self_hosted": self_hosted,
            "apis": api_rows,
            "break_even_requests_per_month": break_evens,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved cost model -> {args.output_json}")


if __name__ == "__main__":
    main()
