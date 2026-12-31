"""vLLM engine configuration and KV-cache memory estimator.

Centralizes every inference-optimization knob for the Sovereign AI Engine:
  - Model quantization (none/bf16, awq, gptq, fp8, bitsandbytes)
  - Continuous batching (max_num_seqs, max_num_batched_tokens, scheduling_policy)
  - KV caching / PagedAttention (gpu_memory_utilization, kv_cache_dtype,
    block_size, enable_prefix_caching)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelArchSpec:
    """Transformer KV-cache architecture constants (defaults match Qwen2.5-7B-Instruct)."""

    num_hidden_layers: int = 28
    num_key_value_heads: int = 4  # Grouped-Query Attention (GQA)
    head_dim: int = 128
    weight_params_billions: float = 7.62


QWEN25_7B_SPEC = ModelArchSpec()


@dataclass
class VLLMEngineConfig:
    """Validated configuration passed to vLLM OpenAI-compatible server."""

    model: str = field(default_factory=lambda: os.getenv("MODEL_PATH", "Qwen/Qwen2.5-7B-Instruct"))
    served_model_name: str = field(default_factory=lambda: os.getenv("SERVED_MODEL_NAME", "sovereign-json-7b"))
    host: str = field(default_factory=lambda: os.getenv("VLLM_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("VLLM_PORT", "8001")))
    dtype: str = field(default_factory=lambda: os.getenv("VLLM_DTYPE", "auto"))

    # Quantization
    quantization: str | None = field(default_factory=lambda: os.getenv("VLLM_QUANTIZATION") or None)

    # Continuous batching controls
    max_num_seqs: int = field(default_factory=lambda: int(os.getenv("VLLM_MAX_NUM_SEQS", "64")))
    max_num_batched_tokens: int = field(default_factory=lambda: int(os.getenv("VLLM_MAX_NUM_BATCHED_TOKENS", "4096")))
    scheduling_policy: str = field(default_factory=lambda: os.getenv("VLLM_SCHEDULING_POLICY", "fcfs"))

    # KV caching / PagedAttention controls
    max_model_len: int = field(default_factory=lambda: int(os.getenv("VLLM_MAX_MODEL_LEN", "2048")))
    gpu_memory_utilization: float = field(default_factory=lambda: float(os.getenv("VLLM_GPU_MEM_UTIL", "0.90")))
    kv_cache_dtype: str = field(default_factory=lambda: os.getenv("VLLM_KV_CACHE_DTYPE", "auto"))
    block_size: int = field(default_factory=lambda: int(os.getenv("VLLM_BLOCK_SIZE", "16")))
    enable_prefix_caching: bool = field(
        default_factory=lambda: os.getenv("VLLM_ENABLE_PREFIX_CACHING", "true").lower() in {"1", "true", "yes"}
    )
    enable_chunked_prefill: bool = field(
        default_factory=lambda: os.getenv("VLLM_ENABLE_CHUNKED_PREFILL", "true").lower() in {"1", "true", "yes"}
    )

    # Optional LoRA hot-serving
    enable_lora: bool = field(
        default_factory=lambda: os.getenv("VLLM_ENABLE_LORA", "false").lower() in {"1", "true", "yes"}
    )
    lora_name: str = field(default_factory=lambda: os.getenv("VLLM_LORA_NAME", "json-extractor-dpo"))
    lora_path: str | None = field(default_factory=lambda: os.getenv("VLLM_LORA_PATH") or None)
    max_lora_rank: int = field(default_factory=lambda: int(os.getenv("VLLM_MAX_LORA_RANK", "16")))

    def validate(self) -> None:
        if self.quantization not in {None, "awq", "awq_marlin", "gptq", "gptq_marlin", "fp8", "bitsandbytes"}:
            raise ValueError(f"Unsupported quantization mode: {self.quantization}")
        if self.kv_cache_dtype not in {"auto", "fp8", "fp8_e5m2", "fp8_e4m3"}:
            raise ValueError(f"Unsupported kv_cache_dtype: {self.kv_cache_dtype}")
        if not (0.1 <= self.gpu_memory_utilization <= 0.98):
            raise ValueError("gpu_memory_utilization must be between 0.1 and 0.98")
        if self.block_size not in {8, 16, 32}:
            raise ValueError("block_size must be 8, 16, or 32")
        if self.max_num_seqs < 1 or self.max_num_batched_tokens < 64:
            raise ValueError("max_num_seqs must be >= 1 and max_num_batched_tokens must be >= 64")
        if self.enable_lora and not self.lora_path:
            raise ValueError("lora_path must be set when enable_lora=True")

    def to_cli_args(self) -> list[str]:
        """Build CLI arguments for `python -m vllm.entrypoints.openai.api_server`."""
        self.validate()
        args = [
            "--model", self.model,
            "--served-model-name", self.served_model_name,
            "--host", self.host,
            "--port", str(self.port),
            "--dtype", self.dtype,
            "--max-model-len", str(self.max_model_len),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--max-num-seqs", str(self.max_num_seqs),
            "--max-num-batched-tokens", str(self.max_num_batched_tokens),
            "--scheduling-policy", self.scheduling_policy,
            "--kv-cache-dtype", self.kv_cache_dtype,
            "--block-size", str(self.block_size),
        ]
        if self.quantization:
            args.extend(["--quantization", self.quantization])
        if self.enable_prefix_caching:
            args.append("--enable-prefix-caching")
        if self.enable_chunked_prefill:
            args.append("--enable-chunked-prefill")
        if self.enable_lora and self.lora_path:
            args.extend([
                "--enable-lora",
                "--max-lora-rank", str(self.max_lora_rank),
                "--lora-modules", f"{self.lora_name}={self.lora_path}",
            ])
        return args


def estimate_memory_gb(
    gpu_vram_gb: float,
    gpu_memory_utilization: float = 0.90,
    weight_bytes_per_param: float = 2.0,
    kv_bytes_per_element: float = 2.0,
    avg_seq_len: int = 512,
    arch: ModelArchSpec = QWEN25_7B_SPEC,
) -> dict[str, float]:
    """Estimate static weights, available KV-cache pool, and max concurrent sequences.

    KV cache per token (bytes):
        2 (K and V) * num_hidden_layers * num_key_value_heads * head_dim * kv_bytes_per_element
    """
    usable_vram_gb = gpu_vram_gb * gpu_memory_utilization
    weights_gb = arch.weight_params_billions * weight_bytes_per_param
    runtime_overhead_gb = 1.5  # CUDA graphs, activations, PyTorch allocator reserve
    kv_pool_gb = max(0.0, usable_vram_gb - weights_gb - runtime_overhead_gb)

    kv_bytes_per_token = (
        2 * arch.num_hidden_layers * arch.num_key_value_heads * arch.head_dim * kv_bytes_per_element
    )
    kv_bytes_per_seq = kv_bytes_per_token * avg_seq_len
    total_kv_tokens = int((kv_pool_gb * (1024 ** 3)) / kv_bytes_per_token) if kv_pool_gb > 0 else 0
    max_concurrent_seqs = int((kv_pool_gb * (1024 ** 3)) / kv_bytes_per_seq) if kv_pool_gb > 0 else 0

    return {
        "gpu_vram_gb": round(gpu_vram_gb, 2),
        "usable_vram_gb": round(usable_vram_gb, 2),
        "weights_gb": round(weights_gb, 2),
        "runtime_overhead_gb": round(runtime_overhead_gb, 2),
        "kv_pool_gb": round(kv_pool_gb, 2),
        "kv_kb_per_token": round(kv_bytes_per_token / 1024, 2),
        "estimated_total_kv_tokens": float(total_kv_tokens),
        "estimated_max_concurrent_seqs": float(max_concurrent_seqs),
    }


def quantization_bytes_per_param(mode: str | None) -> float:
    """Approximate effective weight bytes/param for capacity planning."""
    mapping = {
        None: 2.0,          # BF16 / FP16
        "fp8": 1.0,         # FP8 weights
        "awq": 0.56,        # INT4 + group scales/zeros
        "awq_marlin": 0.56,
        "gptq": 0.56,
        "gptq_marlin": 0.56,
        "bitsandbytes": 0.55,
    }
    return mapping.get(mode, 2.0)
