<div align="center">
  <h1>🧠 Fine-Tuning Qwen2.5-7B for JSON Extraction</h1>
  <p><em>Extract structured JSON from informal text using QLoRA + DPO</em></p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Model-Qwen2.5--7B--Instruct-blue?style=for-the-badge&logo=huggingface" alt="Model" />
  <img src="https://img.shields.io/badge/Method-QLoRA%20%2B%20DPO-orange?style=for-the-badge" alt="Method" />
  <img src="https://img.shields.io/badge/Hardware-Free%20T4%20GPU-green?style=for-the-badge" alt="Hardware" />
</p>

---

Fine-tuned a 7B LLM to extract structured JSON from informal text — trained only **0.13%** of parameters, on a free **T4 GPU** (Google Colab).

## 🎯 The Task

Given an informal natural language input, the model extracts structured event details as a strict JSON object.

**Input:**
```text
"Don't forget dentist appointment next Tuesday at 11am at the clinic, with Anjali."
```

**Output:**
```json
{
  "event_name": "dentist appointment",
  "date": "2026-07-14",
  "time": "11:00",
  "location": "the clinic",
  "people": ["Anjali"]
}
```

---

## 🛠️ Training Pipeline

```mermaid
graph LR
    A[Dataset Generation] --> B[SFT + QLoRA]
    B --> C[Evaluation]
    C --> D[DPO Training]
    D --> E[Final Evaluation]
    E --> F[Merge Adapters]
```

| Metric / Step | Details |
| :--- | :--- |
| **Base model** | Qwen2.5-7B-Instruct |
| **Training method** | QLoRA (4-bit quantization + LoRA adapters) |
| **Trainable parameters** | ~10M / 7.6B (0.13%) |
| **SFT dataset** | 270 programmatically generated examples |
| **DPO dataset** | 26 hand-crafted preference pairs |
| **Hardware** | Free Google Colab T4 GPU (16GB VRAM) |
| **SFT training time** | ~45 min |
| **DPO training time** | ~8 min |

---

## 📊 Results

| Stage | JSON Valid | Schema Correct | Exact Match |
| :--- | :center: | :center: | :center: |
| **Base model (no fine-tuning)** | 100% (10/10) | 100% (10/10) | 0% (0/10) |
| **SFT + QLoRA + DPO** | 100% (10/10) | 100% (10/10) | 60% (6/10) |

> 💡 **Key insight:** The base model already knew how to output valid JSON. Fine-tuning taught it the specific task rules — correct date resolution, no hallucinated people, exact field names, and formats. DPO then sharpened it by explicitly penalizing real failure modes observed after SFT.

---

## 🐛 Real Failure Modes Fixed by DPO

| Failure type | Example (Before DPO) |
| :--- | :--- |
| **Wrong "next Tuesday" date** | Got Jul 11 (Saturday) instead of Jul 14 (Tuesday) |
| **Hallucinated people** | Added "Priya" when no person was mentioned |
| **Wrong time format** | Output "11am" instead of "11:00" |
| **Null as string** | Output `"null"` instead of JSON `null` |
| **Prose before JSON** | Added "Sure! Here's the event:" before JSON |

---

## 🚀 How to Reproduce

Open `lora_dpo_json_extraction.ipynb` in Google Colab, connect a T4 GPU, and run the cells in order.

### Requirements 
*(Automatically installed in the notebook)*
```text
transformers>=5.12
peft>=0.19
trl>=1.6
bitsandbytes>=0.49
datasets
accelerate
```

### Steps:
1. Run dataset generation cells → creates `train.jsonl`, `val.jsonl`, `dpo_train.jsonl`.
2. Load Qwen2.5-7B-Instruct in 4-bit with QLoRA adapters.
3. Run SFT training (~45 min on T4).
4. Evaluate base vs SFT model.
5. Run DPO training on preference pairs (~8 min).
6. Evaluate final model.
7. Merge adapter into base model and save.

*⚠️ Tip: Mount Google Drive before training to persist checkpoints across sessions.*

---

## ⚙️ Configurations

### LoRA Config
```python
LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)
```

### DPO Config
```python
DPOConfig(
    learning_rate=5e-6,
    beta=0.1,
    num_train_epochs=2,
    max_length=512,
)
```
