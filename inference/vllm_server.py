"""Launcher for the vLLM OpenAI-compatible inference server.

Enables:
  - Continuous batching (`--max-num-seqs`, `--max-num-batched-tokens`)
  - PagedAttention & KV prefix caching (`--enable-prefix-caching`, `--kv-cache-dtype`)
  - Quantized weights (`--quantization awq|fp8|bitsandbytes`)
  - Optional LoRA adapter hot-serving (`--enable-lora`)

Run locally on a GPU VM:
    python inference/vllm_server.py
Print the exact command without launching:
    python inference/vllm_server.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.engine_config import VLLMEngineConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch vLLM server with Sovereign AI Engine defaults.")
    parser.add_argument("--dry-run", action="store_true", help="Print the vLLM command and exit.")
    args = parser.parse_args()

    cfg = VLLMEngineConfig()
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", *cfg.to_cli_args()]

    if args.dry_run:
        print(" ".join(cmd))
        return

    print(f"Starting vLLM server: {' '.join(cmd)}")
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
