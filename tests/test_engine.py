"""Unit & smoke tests for the Sovereign AI Engine."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import _parse_event_output, _percentile, app
from benchmarks.benchmark_serving import summarize_run
from benchmarks.cost_model import (
    APIProfile,
    GPUProfile,
    break_even_requests_per_month,
    compute_api_cost,
    compute_self_hosted_cost,
)
from benchmarks.eval_quality import aggregate_scores, score_prediction
from inference.engine_config import VLLMEngineConfig, estimate_memory_gb
from training.generate_dataset import _next_weekday, generate_all


def test_next_weekday_matches_notebook_rules() -> None:
    wed = dt.date(2026, 7, 1)
    assert _next_weekday(wed, 5, "this") == dt.date(2026, 7, 4)   # this Saturday
    assert _next_weekday(wed, 0, "next") == dt.date(2026, 7, 6)   # next Monday
    assert _next_weekday(wed, 1, "next") == dt.date(2026, 7, 7)   # next Tuesday
    assert _next_weekday(wed, 4, "next") == dt.date(2026, 7, 10)  # next Friday
    assert _next_weekday(wed, 5, "next") == dt.date(2026, 7, 11)  # next Saturday


def test_generate_dataset(tmp_path: Path) -> None:
    counts = generate_all(output_dir=tmp_path, train_count=20, val_count=5, eval_count=15, seed=7)
    assert counts == {"train": 20, "val": 5, "dpo_train": 26, "eval_cases": 15}
    sample = json.loads((tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert [m["role"] for m in sample["messages"]] == ["system", "user", "assistant"]
    parsed = json.loads(sample["messages"][2]["content"])
    assert set(parsed.keys()) == {"event_name", "date", "time", "location", "people"}


def test_vllm_config_and_memory_estimator() -> None:
    cfg = VLLMEngineConfig(
        model="Qwen/Qwen2.5-7B-Instruct",
        quantization="awq",
        enable_prefix_caching=True,
        max_num_seqs=32,
    )
    cli = cfg.to_cli_args()
    assert "--quantization" in cli and "awq" in cli
    assert "--enable-prefix-caching" in cli
    assert "--max-num-seqs" in cli and "32" in cli

    est_bf16 = estimate_memory_gb(24.0, weight_bytes_per_param=2.0)
    est_awq = estimate_memory_gb(24.0, weight_bytes_per_param=0.56)
    assert est_awq["kv_pool_gb"] > est_bf16["kv_pool_gb"]
    assert est_awq["estimated_max_concurrent_seqs"] > est_bf16["estimated_max_concurrent_seqs"]


def test_schema_parsing_and_quality_scoring() -> None:
    good = '{"event_name": "coffee", "date": "2026-07-02", "time": "15:00", "location": null, "people": ["Priya"]}'
    ev, valid_json, schema_valid, err = _parse_event_output(good)
    assert valid_json and schema_valid and err is None and ev is not None
    assert ev.event_name == "coffee"

    bad_prose = 'Sure! Here is JSON:\n' + good
    res = score_prediction(bad_prose, json.loads(good))
    assert not res["valid_json"] and res["failure_type"] == "prose_wrapped"

    summary = aggregate_scores(
        "test",
        [score_prediction(good, json.loads(good)), res],
        [10.0, 20.0],
    )
    assert summary["exact_match_pct"] == 50.0
    assert summary["latency_p95_ms"] == 20.0


def test_fastapi_mock_endpoints(monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_BACKEND", "mock")
    from api import app as api_module

    api_module.runtime.backend = "mock"
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/ready").json()["ready"] is True
    assert client.get("/v1/info").json()["backend"] == "mock"

    resp = client.post(
        "/v1/extract",
        json={"text": "Grab coffee with Priya at 3pm at the office.", "today": "2026-07-01"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid_json"] is True
    assert body["schema_valid"] is True
    assert body["event"]["time"] == "15:00"
    assert body["event"]["people"] == ["Priya"]

    batch = client.post(
        "/v1/extract/batch",
        json={
            "items": [
                {"text": "Lunch at noon with Rahul.", "today": "2026-07-01"},
                {"text": "Team sync at 10am at the office.", "today": "2026-07-01"},
            ]
        },
    )
    assert batch.status_code == 200
    assert len(batch.json()["results"]) == 2
    assert client.get("/metrics").json()["total_requests"] >= 3


def test_percentiles_and_serving_summary() -> None:
    assert _percentile([10.0, 20.0, 30.0, 40.0, 100.0], 95) == 88.0
    s = summarize_run(
        concurrency=4,
        total_wall_s=2.0,
        latencies_ms=[100.0, 150.0, 200.0, 250.0],
        ttfts_ms=[20.0, 25.0, 30.0, 35.0],
        completion_tokens=200,
        errors=0,
        valid_json_count=4,
    )
    assert s["throughput_rps"] == 2.0
    assert s["output_tokens_per_s"] == 100.0
    assert s["valid_json_rate_pct"] == 100.0


def test_cost_model_math() -> None:
    gpu = GPUProfile("L4", hourly_usd=0.80, est_output_tok_per_s=280.0)
    api = APIProfile("RefAPI", input_usd_per_1m=2.50, output_usd_per_1m=10.00)
    self_cost = compute_self_hosted_cost(gpu, monthly_requests=1_000_000, prompt_tokens=140, completion_tokens=45)
    api_cost = compute_api_cost(api, monthly_requests=1_000_000, prompt_tokens=140, completion_tokens=45)
    assert self_cost["monthly_usd"] == 584.0
    assert api_cost["monthly_usd"] == 800.0
    assert break_even_requests_per_month(584.0, api, 140, 45) == 730_000
