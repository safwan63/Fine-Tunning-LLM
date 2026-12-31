"""Fine-tune Qwen2.5-7B-Instruct with Unsloth + Hugging Face PEFT (QLoRA SFT + DPO).

Replaces the slower Colab Transformers loop with Unsloth's fused kernels,
gradient checkpointing ("unsloth"), and native LoRA/QLoRA support while keeping
adapters compatible with Hugging Face PEFT and vLLM LoRA hot-serving.

Example (on an NVIDIA GPU / Colab T4 / private GPU VM):
    python training/train_unsloth.py \
        --model-name unsloth/Qwen2.5-7B-Instruct-bnb-4bit \
        --train-file data/train.jsonl \
        --val-file data/val.jsonl \
        --dpo-file data/dpo_train.jsonl \
        --output-dir artifacts/qwen25-7b-json-dpo \
        --export-merged
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unsloth + PEFT QLoRA SFT + DPO fine-tuning pipeline.")
    parser.add_argument(
        "--model-name",
        default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        help="Open-weight Hugging Face or Unsloth model ID.",
    )
    parser.add_argument("--train-file", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--dpo-file", type=Path, default=Path("data/dpo_train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qwen25-7b-json"))
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--sft-lr", type=float, default=2e-4)
    parser.add_argument("--dpo-epochs", type=int, default=2)
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--skip-dpo", action="store_true", help="Run SFT only.")
    parser.add_argument("--export-merged", action="store_true", help="Save merged 16-bit weights for vLLM/AWQ.")
    parser.add_argument(
        "--export-gguf",
        choices=["q4_k_m", "q8_0", "f16"],
        default=None,
        help="Optional GGUF export for local CPU/llama.cpp inference.",
    )
    return parser.parse_args()


def _format_chat_dataset(dataset, tokenizer):
    def _apply(batch):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    return dataset.map(_apply, batched=True)


def run_training(args: argparse.Namespace) -> None:
    try:
        from unsloth import FastLanguageModel, PatchDPOTrainer, is_bfloat16_supported
    except ImportError as exc:
        raise SystemExit(
            "Unsloth is required for GPU training. Install GPU dependencies with:\n"
            "  pip install -r requirements-gpu.txt\n"
            "and run on a CUDA-enabled machine or Google Colab."
        ) from exc

    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    os.makedirs(args.output_dir, exist_ok=True)
    sft_adapter_dir = args.output_dir / "sft-lora-adapter"
    final_adapter_dir = args.output_dir / "dpo-lora-adapter"
    merged_dir = args.output_dir / "merged-16bit"

    print(f"[1/4] Loading {args.model_name} in 4-bit via Unsloth...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    model.print_trainable_parameters()

    use_bf16 = is_bfloat16_supported()

    print("[2/4] Running SFT with QLoRA...")
    raw_ds = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.val_file)},
    )
    train_ds = _format_chat_dataset(raw_ds["train"], tokenizer)
    val_ds = _format_chat_dataset(raw_ds["validation"], tokenizer)

    sft_trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(
            output_dir=str(args.output_dir / "sft-checkpoints"),
            dataset_text_field="text",
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.sft_epochs,
            learning_rate=args.sft_lr,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="epoch",
            fp16=not use_bf16,
            bf16=use_bf16,
            max_length=args.max_seq_length,
            optim="adamw_8bit",
            seed=42,
        ),
    )
    sft_trainer.train()
    sft_trainer.save_model(str(sft_adapter_dir))
    tokenizer.save_pretrained(str(sft_adapter_dir))
    print(f"Saved SFT LoRA adapter -> {sft_adapter_dir}")

    if not args.skip_dpo:
        print("[3/4] Running DPO preference alignment...")
        PatchDPOTrainer()
        dpo_ds = load_dataset("json", data_files={"train": str(args.dpo_file)})["train"]

        dpo_trainer = DPOTrainer(
            model=model,
            ref_model=None,  # Uses implicit PEFT reference adapter (zero extra VRAM)
            args=DPOConfig(
                output_dir=str(args.output_dir / "dpo-checkpoints"),
                per_device_train_batch_size=1,
                gradient_accumulation_steps=args.grad_accum,
                num_train_epochs=args.dpo_epochs,
                learning_rate=args.dpo_lr,
                beta=args.dpo_beta,
                logging_steps=5,
                fp16=not use_bf16,
                bf16=use_bf16,
                remove_unused_columns=False,
                max_length=min(512, args.max_seq_length),
                optim="adamw_8bit",
                seed=42,
            ),
            train_dataset=dpo_ds,
            processing_class=tokenizer,
        )
        dpo_trainer.train()
        dpo_trainer.save_model(str(final_adapter_dir))
        tokenizer.save_pretrained(str(final_adapter_dir))
        print(f"Saved DPO LoRA adapter -> {final_adapter_dir}")

    print("[4/4] Exporting model artifacts...")
    if args.export_merged:
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        print(f"Saved merged 16-bit model -> {merged_dir}")

    if args.export_gguf:
        gguf_dir = args.output_dir / f"gguf-{args.export_gguf}"
        model.save_pretrained_gguf(str(gguf_dir), tokenizer, quantization_method=args.export_gguf)
        print(f"Saved GGUF ({args.export_gguf}) -> {gguf_dir}")


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()
