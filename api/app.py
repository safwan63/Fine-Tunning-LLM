"""FastAPI inference gateway for the Sovereign AI Engine.

Supports three backends via `INFERENCE_BACKEND`:
  - vllm         : Calls a local vLLM OpenAI-compatible server (continuous batching + KV caching).
  - transformers : Direct local Hugging Face model inference (no vLLM required).
  - mock         : Deterministic local stub for CPU testing / CI / smoke checks.

Integrates Arize observability (Phoenix OTLP or Arize AX) and tracks live P50/P95/P99 latency.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException

from api.observability import ArizeTracer, set_span_attributes
from api.schemas import (
    BatchExtractRequest,
    BatchExtractResponse,
    EventExtraction,
    ExtractRequest,
    ExtractResponse,
    ServiceInfo,
)

SYSTEM_PROMPT_TEMPLATE = (
    "You are an assistant that extracts event details from informal messages "
    "into JSON. Today's date is {today}. Always respond with valid JSON only, "
    "matching this schema: "
    '{{"event_name": string, "date": "YYYY-MM-DD", "time": "HH:MM" or null, '
    '"location": string or null, "people": [string]}}'
)

FEW_SHOT_EXAMPLES: list[tuple[str, str, str]] = [
    (
        "2026-07-01",
        "Hey can we grab coffee with Priya tomorrow at 3pm?",
        '{"event_name": "coffee", "date": "2026-07-02", "time": "15:00", "location": null, "people": ["Priya"]}',
    ),
    (
        "2026-07-01",
        "Reminder: team sync next Monday 10am at the office.",
        '{"event_name": "team sync", "date": "2026-07-06", "time": "10:00", "location": "the office", "people": []}',
    ),
    (
        "2026-07-01",
        "Let's schedule a book club next week evening, just me and Divya and Sanjay.",
        '{"event_name": "book club", "date": "2026-07-08", "time": null, "location": null, "people": ["Divya", "Sanjay"]}',
    ),
]


def _build_messages(text: str, today: str, prompt_mode: str = "zero_shot") -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(today=today)}
    ]
    if prompt_mode == "few_shot":
        for ex_today, ex_user, ex_assistant in FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": f"(Today: {ex_today}) {ex_user}"})
            messages.append({"role": "assistant", "content": ex_assistant})
    messages.append({"role": "user", "content": text})
    return messages


def _parse_event_output(raw: str) -> tuple[EventExtraction | None, bool, bool, str | None]:
    """Validate raw model output against strict JSON + EventExtraction schema."""
    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        return None, False, False, f"Invalid JSON: {exc}"

    if not isinstance(parsed, dict):
        return None, True, False, "Top-level JSON value must be an object."

    try:
        event = EventExtraction.model_validate(parsed)
        return event, True, True, None
    except Exception as exc:
        return None, True, False, f"Schema validation error: {exc}"


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return round(sorted_values[low] + frac * (sorted_values[high] - sorted_values[low]), 2)


class MetricsStore:
    """In-memory rolling latency/token/validity tracker for `/metrics`."""

    def __init__(self, max_samples: int = 2000) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.valid_json_count = 0
        self.schema_valid_count = 0
        self.error_count = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._latencies_ms: deque[float] = deque(maxlen=max_samples)

    def record(
        self,
        latency_ms: float,
        valid_json: bool,
        schema_valid: bool,
        had_error: bool,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            self.valid_json_count += int(valid_json)
            self.schema_valid_count += int(schema_valid)
            self.error_count += int(had_error)
            self.prompt_tokens += prompt_tokens or 0
            self.completion_tokens += completion_tokens or 0
            self._latencies_ms.append(latency_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lats = sorted(self._latencies_ms)
            total = self.total_requests
            return {
                "total_requests": total,
                "error_count": self.error_count,
                "valid_json_rate": round(self.valid_json_count / total, 4) if total else 0.0,
                "schema_valid_rate": round(self.schema_valid_count / total, 4) if total else 0.0,
                "prompt_tokens_total": self.prompt_tokens,
                "completion_tokens_total": self.completion_tokens,
                "latency_ms": {
                    "p50": _percentile(lats, 50),
                    "p95": _percentile(lats, 95),
                    "p99": _percentile(lats, 99),
                    "mean": round(sum(lats) / len(lats), 2) if lats else 0.0,
                },
            }


def _mock_extract(text: str, today: str) -> tuple[str, int, int]:
    """Lightweight deterministic parser used only when INFERENCE_BACKEND=mock."""
    lower = text.lower()
    time_match = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", lower)
    parsed_time: str | None = None
    if time_match:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2) or "0")
        ampm = time_match.group(3)
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        parsed_time = f"{hour:02d}:{minute:02d}"
    elif "noon" in lower:
        parsed_time = "12:00"

    event_name = "event"
    for candidate in (
        "dentist appointment",
        "doctor appointment",
        "design review",
        "team sync",
        "client call",
        "birthday party",
        "book club",
        "coffee",
        "lunch",
        "dinner",
    ):
        if candidate in lower:
            event_name = candidate
            break

    location = None
    for loc in ("the office", "the clinic", "Cafe Coffee Day", "my place", "Zoom", "Google Meet"):
        if loc.lower() in lower:
            location = loc
            break

    people: list[str] = []
    for person in ("Priya", "Rohan", "Anjali", "Karthik", "Meera", "Vivek", "Rahul", "Nisha", "Divya", "Sanjay"):
        if re.search(rf"\b{re.escape(person)}\b", text):
            people.append(person)

    payload = {
        "event_name": event_name,
        "date": today,
        "time": parsed_time,
        "location": location,
        "people": people,
    }
    raw = json.dumps(payload, ensure_ascii=False)
    prompt_tokens = max(1, len(text.split()) + 60)
    completion_tokens = max(1, len(raw.split()))
    return raw, prompt_tokens, completion_tokens


class EngineRuntime:
    """Holds HTTP client, optional local Transformers model, tracer, and metrics."""

    def __init__(self) -> None:
        self.backend = os.getenv("INFERENCE_BACKEND", "vllm").lower()
        self.model = os.getenv("SERVED_MODEL_NAME", "sovereign-json-7b")
        self.vllm_base_url = os.getenv("VLLM_BASE_URL", "http://localhost:8001/v1").rstrip("/")
        self.request_timeout_s = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))
        self.http_client: httpx.AsyncClient | None = None
        self.tracer = ArizeTracer()
        self.metrics = MetricsStore()
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None

    async def startup(self) -> None:
        if self.backend == "vllm":
            limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
            self.http_client = httpx.AsyncClient(timeout=self.request_timeout_s, limits=limits)
        elif self.backend == "transformers":
            self._load_transformers()

    async def shutdown(self) -> None:
        if self.http_client is not None:
            await self.http_client.aclose()

    def _load_transformers(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = os.getenv("MODEL_PATH", "Qwen/Qwen2.5-7B-Instruct")
        self._hf_tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._hf_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self._hf_model.eval()
        self._hf_model.config.use_cache = True
        self.model = model_path

    async def generate(self, req: ExtractRequest) -> tuple[str, int | None, int | None]:
        messages = _build_messages(req.text, req.today, req.prompt_mode)

        if self.backend == "mock":
            return _mock_extract(req.text, req.today)

        if self.backend == "vllm":
            if self.http_client is None:
                raise RuntimeError("HTTP client is not initialized.")
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
                "response_format": {"type": "json_object"},
            }
            resp = await self.http_client.post(f"{self.vllm_base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            raw = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            return raw, usage.get("prompt_tokens"), usage.get("completion_tokens")

        if self.backend == "transformers":
            return await asyncio.to_thread(self._generate_transformers, messages, req)

        raise ValueError(f"Unsupported INFERENCE_BACKEND: {self.backend!r}")

    def _generate_transformers(
        self,
        messages: list[dict[str, str]],
        req: ExtractRequest,
    ) -> tuple[str, int, int]:
        import torch

        text = self._hf_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._hf_tokenizer(text, return_tensors="pt").to(self._hf_model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            out = self._hf_model.generate(
                **inputs,
                max_new_tokens=req.max_tokens,
                temperature=max(req.temperature, 1e-4),
                do_sample=req.temperature > 0,
                use_cache=True,
                pad_token_id=self._hf_tokenizer.eos_token_id,
            )
        gen_ids = out[0][prompt_tokens:]
        raw = self._hf_tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return raw, prompt_tokens, int(gen_ids.shape[0])


runtime = EngineRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await runtime.startup()
    try:
        yield
    finally:
        await runtime.shutdown()


app = FastAPI(
    title="Sovereign AI Engine",
    description="Open-weight Qwen2.5-7B JSON Extraction API powered by vLLM, FastAPI, Docker, and Arize.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "backend": runtime.backend}


@app.get("/ready")
async def ready() -> dict[str, Any]:
    if runtime.backend != "vllm":
        return {"ready": True, "backend": runtime.backend}
    if runtime.http_client is None:
        raise HTTPException(status_code=503, detail="Client not initialized")
    try:
        root_url = runtime.vllm_base_url.removesuffix("/v1")
        resp = await runtime.http_client.get(f"{root_url}/health", timeout=5.0)
        return {"ready": resp.status_code == 200, "vllm_status": resp.status_code}
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"vLLM not reachable: {exc}") from exc


@app.get("/v1/info", response_model=ServiceInfo)
async def info() -> ServiceInfo:
    return ServiceInfo(
        service="sovereign-ai-engine",
        version="1.0.0",
        backend=runtime.backend,
        model=runtime.model,
        vllm_base_url=runtime.vllm_base_url if runtime.backend == "vllm" else None,
        observability_mode=runtime.tracer.mode,
        observability_enabled=runtime.tracer.enabled,
    )


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    return runtime.metrics.snapshot()


@app.post("/v1/extract", response_model=ExtractResponse)
async def extract(req: ExtractRequest) -> ExtractResponse:
    t0 = time.perf_counter()
    with runtime.tracer.span(
        "json_extraction",
        {
            "openinference.span.kind": "LLM",
            "llm.model_name": runtime.model,
            "sovereign.backend": runtime.backend,
            "sovereign.prompt_mode": req.prompt_mode,
            "input.value": req.text,
            "sovereign.today": req.today,
        },
    ) as span:
        try:
            raw, prompt_tokens, completion_tokens = await runtime.generate(req)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            event, valid_json, schema_valid, err = _parse_event_output(raw)
            had_error = err is not None
            runtime.metrics.record(
                latency_ms=latency_ms,
                valid_json=valid_json,
                schema_valid=schema_valid,
                had_error=had_error,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
            set_span_attributes(
                span,
                {
                    "output.value": raw,
                    "llm.token_count.prompt": prompt_tokens,
                    "llm.token_count.completion": completion_tokens,
                    "sovereign.latency_ms": latency_ms,
                    "sovereign.valid_json": valid_json,
                    "sovereign.schema_valid": schema_valid,
                },
            )
            return ExtractResponse(
                event=event,
                raw_output=raw,
                valid_json=valid_json,
                schema_valid=schema_valid,
                backend=runtime.backend,
                model=runtime.model,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                error=err,
            )
        except httpx.HTTPError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            runtime.metrics.record(latency_ms, False, False, True, None, None)
            set_span_attributes(span, {"error": True, "error.message": str(exc)})
            raise HTTPException(status_code=502, detail=f"Upstream inference error: {exc}") from exc


@app.post("/v1/extract/batch", response_model=BatchExtractResponse)
async def extract_batch(req: BatchExtractRequest) -> BatchExtractResponse:
    t0 = time.perf_counter()
    results = await asyncio.gather(*(extract(item) for item in req.items))
    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    rps = round(len(results) / max(total_ms / 1000.0, 1e-6), 2)
    return BatchExtractResponse(
        results=list(results),
        total_latency_ms=total_ms,
        requests_per_second=rps,
    )
