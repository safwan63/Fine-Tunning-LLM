<div align="center">
  <h1>Sovereign AI Engine — Qwen2.5-7B JSON Extraction</h1>
  <p><em>End-to-end open-weight LLM fine-tuning (QLoRA + DPO), vLLM inference optimization, FastAPI + Docker deployment, Arize observability, and benchmarking</em></p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Model-Qwen2.5--7B--Instruct-blue?style=for-the-badge&logo=huggingface" alt="Model" />
  <img src="https://img.shields.io/badge/Fine--Tuning-Unsloth%20%2B%20PEFT%20QLoRA%20%2B%20DPO-orange?style=for-the-badge" alt="Method" />
  <img src="https://img.shields.io/badge/Serving-vLLM%20%2B%20FastAPI%20%2B%20Docker-green?style=for-the-badge" alt="Serving" />
  <img src="https://img.shields.io/badge/Observability-Arize%20Phoenix%20%2F%20AX-purple?style=for-the-badge" alt="Observability" />
</p>

---

## Architecture

```mermaid
flowchart LR
    A[generate_dataset.py<br/>SFT + DPO + Eval JSONL] --> B[Unsloth + PEFT<br/>QLoRA SFT + DPO]
    B --> C[Merge & Quantize<br/>BF16 / AWQ / GGUF]
    C --> D[vLLM Server<br/>Continuous Batching<br/>PagedAttention KV Cache]
    D --> E[FastAPI Gateway<br/>/v1/extract + /metrics]
    E --> F[Arize Phoenix / AX<br/>OTLP Tracing]
    E --> G[Benchmarks<br/>Quality · P95 · Throughput · Cost]
```

## Sovereign AI Engine Checklist

| Pillar | Requirement | Implementation |
| :--- | :--- | :--- |
| **LLM fine-tuning** | PEFT, LoRA / QLoRA | [lora_dpo_json_extraction.ipynb](lora_dpo_json_extraction.ipynb) (Colab HF PEFT) & [training/train_unsloth.py](training/train_unsloth.py) (Unsloth + PEFT) |
| | Reproducible datasets | [training/generate_dataset.py](training/generate_dataset.py) → `train.jsonl` (270), `val.jsonl` (30), `dpo_train.jsonl` (26), `eval_cases.jsonl` (50) |
| | Fine-tuning vs prompting | [benchmarks/eval_quality.py](benchmarks/eval_quality.py) (`zero_shot`, `few_shot`, fine-tuned) |
| **Inference optimization** | Model quantization | [inference/quantize_model.py](inference/quantize_model.py) (AWQ W4A16, bitsandbytes 4-bit NF4, FP8/INT4 capacity planner) |
| | Continuous batching | [inference/engine_config.py](inference/engine_config.py) & [inference/vllm_server.py](inference/vllm_server.py) (`--max-num-seqs`, `--max-num-batched-tokens`, chunked prefill) |
| | KV caching | vLLM PagedAttention + `--enable-prefix-caching`, `--kv-cache-dtype`, `--block-size`, plus memory estimator |
| **Model deployment** | Open-weight models | `Qwen/Qwen2.5-7B-Instruct` |
| | Local inference | `INFERENCE_BACKEND=vllm|transformers|mock` |
| | API deployment | [api/app.py](api/app.py) & [api/schemas.py](api/schemas.py) (`/health`, `/ready`, `/v1/info`, `/v1/extract`, `/v1/extract/batch`, `/metrics`) |
| | Docker containers | [Dockerfile](Dockerfile), [Dockerfile.vllm](Dockerfile.vllm), [docker-compose.yml](docker-compose.yml) |
| **Model benchmarking** | Quality evaluation | [benchmarks/eval_quality.py](benchmarks/eval_quality.py) (JSON valid, schema valid, exact match, per-field accuracy, failure modes) |
| | P95 latency & throughput | [benchmarks/benchmark_serving.py](benchmarks/benchmark_serving.py) (P50/P90/P95/P99 latency, streaming TTFT, RPS, tok/s across concurrency sweeps) |
| | Cost modeling | [benchmarks/cost_model.py](benchmarks/cost_model.py) (self-hosted GPU vs API monthly cost, $/1K req, $/1M tok, break-even volume) |
| **Observability** | Arize | [api/observability.py](api/observability.py) (Arize Phoenix local OTLP collector + optional Arize AX cloud export) |

---

## Task & Schema

Extract structured event details from informal text as strict JSON:

**Input:**
```text
"Don't forget dentist appointment next Tuesday at 11am at the clinic, with Anjali."
```

**Output:**
```json
{
  "event_name": "dentist appointment",
  "date": "2026-07-07",
  "time": "11:00",
  "location": "the clinic",
  "people": ["Anjali"]
}
```
*(Relative to `today = 2026-07-01` Wednesday; "next Tuesday" resolves to Tuesday of the following week, `2026-07-07`. If `today = 2026-07-07`, it resolves to `2026-07-14`.)*

---

## Recorded Colab Training Results (from `lora_dpo_json_extraction.ipynb`)

Measured on **10 held-out test cases** on a free Google Colab T4 GPU (16 GB VRAM), training **10.1M / 7.63B (0.1323%)** parameters with QLoRA (`r=16`, `lora_alpha=32`, 4-bit NF4):

| Stage | JSON Valid | Schema Correct | Exact Match |
| :--- | :---: | :---: | :---: |
| **Base model (zero-shot prompting)** | 100% (10/10) | 100% (10/10) | 0% (0/10) |
| **SFT + QLoRA** | 100% (10/10) | 100% (10/10) | 60% (6/10) |
| **SFT + QLoRA + DPO** | 100% (10/10) | 100% (10/10) | 60% (6/10) |

> **Note:** On the small 10-case notebook test set, SFT and SFT+DPO tie at 6/10 exact match. Use `training/generate_dataset.py` (50-case `data/eval_cases.jsonl`) and `benchmarks/eval_quality.py` to separate zero-shot, few-shot, SFT, and DPO runs more reliably.

---

## Quickstart

### 1. Generate Reproducible Datasets
```bash
python training/generate_dataset.py --output-dir data --eval-count 50
```

### 2. Fine-Tune with Unsloth + PEFT (GPU / Colab)
```bash
pip install -r requirements-gpu.txt
python training/train_unsloth.py \
  --model-name unsloth/Qwen2.5-7B-Instruct-bnb-4bit \
  --output-dir artifacts/qwen25-7b-json \
  --export-merged
```

### 3. Quantize & Plan KV-Cache Capacity
```bash
# Pure CPU VRAM / KV-cache capacity table (BF16 vs FP8 vs AWQ)
python inference/quantize_model.py --mode plan --avg-seq-len 512

# Post-training AWQ W4A16 quantization (GPU)
python inference/quantize_model.py --mode awq \
  --model-path artifacts/qwen25-7b-json/merged-16bit \
  --output-dir artifacts/qwen25-7b-json-awq
```

### 4. Deploy with Docker Compose (FastAPI + Arize Phoenix + vLLM)
```bash
cp .env.example .env

# CPU-only smoke test (FastAPI mock backend + Arize Phoenix UI on :6006)
docker compose up --build

# Full private GPU VM stack (vLLM + FastAPI + Arize Phoenix)
# Set INFERENCE_BACKEND=vllm in .env, then run:
docker compose --profile gpu up --build
```

Inspect traces in **Arize Phoenix** at `http://localhost:6006` (or set `ARIZE_SPACE_ID` + `ARIZE_API_KEY` for **Arize AX**).

To inspect the exact vLLM launch flags without starting a GPU server:
```bash
python inference/vllm_server.py --dry-run
```

### 5. Run Benchmarks & Cost Modeling
```bash
# Quality eval: compare prompting vs fine-tuning
python benchmarks/eval_quality.py --target api --base-url http://localhost:8000 --prompt-mode few_shot --label "Few-Shot"
python benchmarks/eval_quality.py --target api --base-url http://localhost:8000 --prompt-mode zero_shot --label "Fine-Tuned"

# Serving benchmark: P50/P90/P95/P99 latency, TTFT, throughput (RPS & tok/s)
python benchmarks/benchmark_serving.py \
  --target api \
  --base-url http://localhost:8000 \
  --requests 40 \
  --concurrency-levels 1,4,8,16 \
  --output-json benchmarks/results/serving_bench.json

# Cost model (uses illustrative reference rates — override with --gpu-hourly-usd and --measured-tok-per-s)
python benchmarks/cost_model.py --monthly-requests 1000000 --prompt-tokens 140 --completion-tokens 45 --gpu L4-24GB
```

### 6. Run Tests
```bash
pip install -r requirements.txt
pytest -v
```

---

## Project Structure

```text
├── api/
│   ├── app.py                   # FastAPI gateway (vLLM / Transformers / mock)
│   ├── observability.py         # Arize Phoenix (OTLP) + Arize AX tracing
│   └── schemas.py               # Strict Pydantic request/response & EventExtraction schema
├── benchmarks/
│   ├── benchmark_serving.py     # Async P95 latency, TTFT & throughput sweep
│   ├── cost_model.py            # Self-hosted GPU vs commercial API cost model
│   └── eval_quality.py          # Zero-shot / few-shot / fine-tuned quality evaluation
├── inference/
│   ├── engine_config.py         # vLLM continuous batching, KV cache & quantization config
│   ├── quantize_model.py        # AWQ / bitsandbytes quantization + VRAM/KV planner
│   └── vllm_server.py           # vLLM OpenAI-compatible server launcher
├── training/
│   ├── generate_dataset.py      # Reproducible SFT / DPO / eval JSONL generator
│   └── train_unsloth.py         # Unsloth + PEFT QLoRA SFT + DPO + merge/GGUF export
├── tests/
│   └── test_engine.py           # Unit & API smoke tests
├── Dockerfile                   # FastAPI API container image
├── Dockerfile.vllm              # GPU vLLM serving container image
├── docker-compose.yml           # Full stack: vLLM (gpu profile) + Arize Phoenix + FastAPI
├── .env.example                 # Runtime configuration template
├── requirements.txt             # CPU/API/benchmark dependencies
├── requirements-gpu.txt         # Unsloth / vLLM / AWQ / Arize AX GPU dependencies
└── lora_dpo_json_extraction.ipynb # Original Colab QLoRA + DPO experiment
```
