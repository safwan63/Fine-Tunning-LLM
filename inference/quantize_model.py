"""Post-training inference quantization & VRAM capacity comparison tool.

Supports:
  1. --mode plan : Pure-CPU calculation comparing BF16 vs FP8 vs INT4 (AWQ/GPTQ)
                   weight footprints and PagedAttention KV-cache capacity on T4/L4/A10G/A100/H100.
  2. --mode awq  : Runs AWQ W4A16 quantization via `autoawq` calibrated on `data/train.jsonl`.
  3. --mode bnb  : Verifies 4-bit NF4 load via `bitsandbytes` and reports actual GPU VRAM used.

Example:
    python inference/quantize_model.py --mode plan --avg-seq-len 512
    python inference/quantize_model.py --mode awq --model-path artifacts/qwen25-7b-json/merged-16bit \
        --output-dir artifacts/qwen25-7b-json-awq
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.engine_config import estimate_memory_gb, quantization_bytes_per_param

GPU_PRESETS_GB = {
    "T4-16GB": 16.0,
    "L4-24GB": 24.0,
    "A10G-24GB": 24.0,
    "A100-40GB": 40.0,
    "A100-80GB": 80.0,
    "H100-80GB": 80.0,
}


def print_capacity_plan(avg_seq_len: int, kv_dtype: str) -> None:
    kv_bytes = 1.0 if kv_dtype.startswith("fp8") else 2.0
    modes: list[str | None] = [None, "fp8", "awq"]

    print(f"\nKV-Cache & Quantization Capacity Plan (Qwen2.5-7B-Instruct, avg_seq_len={avg_seq_len}, kv_dtype={kv_dtype})")
    print("-" * 96)
    print(f"{'GPU':<12} {'Weights':<8} {'Weights GB':>10} {'KV Pool GB':>11} {'KV KB/tok':>10} {'KV Tokens':>11} {'Max Seqs':>10}")
    print("-" * 96)
    for gpu_name, vram_gb in GPU_PRESETS_GB.items():
        for mode in modes:
            label = "bf16" if mode is None else mode
            est = estimate_memory_gb(
                gpu_vram_gb=vram_gb,
                weight_bytes_per_param=quantization_bytes_per_param(mode),
                kv_bytes_per_element=kv_bytes,
                avg_seq_len=avg_seq_len,
            )
            print(
                f"{gpu_name:<12} {label:<8} {est['weights_gb']:>10.2f} {est['kv_pool_gb']:>11.2f} "
                f"{est['kv_kb_per_token']:>10.2f} {int(est['estimated_total_kv_tokens']):>11,} "
                f"{int(est['estimated_max_concurrent_seqs']):>10,}"
            )


def _load_calibration_texts(path: Path, limit: int = 128) -> list[str]:
    texts: list[str] = []
    if not path.exists():
        return texts
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if "messages" in row:
                texts.append("\n".join(f"{m['role']}: {m['content']}" for m in row["messages"]))
            elif "text" in row:
                texts.append(row["text"])
            if len(texts) >= limit:
                break
    return texts


def run_awq_quantization(model_path: str, output_dir: Path, calib_file: Path, bits: int = 4, group_size: int = 128) -> None:
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "AWQ quantization requires `autoawq` and `transformers` on a CUDA GPU.\n"
            "Install with: pip install -r requirements-gpu.txt"
        ) from exc

    calib_data = _load_calibration_texts(calib_file, limit=128)
    if not calib_data:
        raise SystemExit(f"No calibration samples found in {calib_file}. Run training/generate_dataset.py first.")

    print(f"Loading merged model from {model_path} for AWQ W{bits}A16 quantization...")
    model = AutoAWQForCausalLM.from_pretrained(model_path, safetensors=True, low_cpu_mem_usage=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)

    quant_config = {
        "zero_point": True,
        "q_group_size": group_size,
        "w_bit": bits,
        "version": "GEMM",
    }
    print(f"Quantizing with config: {quant_config} ({len(calib_data)} calibration samples)...")
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(output_dir), safetensors=True)
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved AWQ quantized model -> {output_dir}")


def run_bnb_verify(model_path: str) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise SystemExit(
            "bitsandbytes verification requires `torch`, `transformers`, and `bitsandbytes`.\n"
            "Install with: pip install -r requirements-gpu.txt"
        ) from exc

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=bnb_config, device_map="auto")
    mem_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"Loaded {model_path} in 4-bit NF4. Tokenizer vocab={len(tokenizer)}, GPU VRAM={mem_gb:.2f} GB")
    del model


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize fine-tuned LLM or plan KV-cache/VRAM capacity.")
    parser.add_argument("--mode", choices=["plan", "awq", "bnb"], default="plan")
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qwen25-7b-json-awq"))
    parser.add_argument("--calib-file", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--avg-seq-len", type=int, default=512)
    parser.add_argument("--kv-dtype", choices=["auto", "fp8"], default="auto")
    args = parser.parse_args()

    if args.mode == "plan":
        print_capacity_plan(avg_seq_len=args.avg_seq_len, kv_dtype=args.kv_dtype)
    elif args.mode == "awq":
        run_awq_quantization(args.model_path, args.output_dir, args.calib_file, args.bits, args.group_size)
    else:
        run_bnb_verify(args.model_path)


if __name__ == "__main__":
    main()
