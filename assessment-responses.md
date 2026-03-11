# Assessment Responses: LLM Fine-Tuning Project

## 1. Project Overview

**Objective:** Fine-tune a large language model for a specific use case using Google Colab.

**Deliverables Completed:**
- Selected **Llama-2 7B** over GPT-3.5 Turbo for fine-tuning
- Defined use case: **Tech Interview Answer Assistant**
- Generated training dataset (100 examples) via GPT-4
- Fine-tuned model using LoRA + 4-bit quantization on Colab T4 GPU
- Successfully ran inference and validated model outputs
- Saved model to Google Drive (merged with 8-bit base to avoid OOM)

---

## 2. Model Choice: Llama-2 vs GPT-3.5 Turbo

| Criterion | Llama-2 (Chosen) | GPT-3.5 Turbo |
|-----------|------------------|----------------|
| **Cost** | Free (Colab GPU) | Paid API for training + inference |
| **Control** | Full ownership, save to Drive | Hosted by OpenAI |
| **Learning** | End-to-end pipeline (LoRA, quantization) | API-only |
| **Colab fit** | Native T4 support with 4-bit quantization | Colab only triggers API calls |

**Rationale:** Llama-2 was chosen for cost-effectiveness, full control over the model, and hands-on exposure to the fine-tuning pipeline (data generation → training → inference → persistence).

---

## 3. Use Case: Tech Interview Answer Assistant

**Prompt used for fine-tuning:**
> A model that acts as a technical interview answer assistant. Given a technical interview question (e.g., algorithms, system design, programming concepts, or frameworks), it responds with a concise, well-structured answer that includes: (1) a clear definition or key concept, (2) main points or step-by-step explanation, (3) a brief code example when relevant, and (4) time/space complexity when applicable. The tone should be confident and professional, suitable for someone preparing for software engineering interviews.

**Sample topics in dataset:** Linked lists, binary trees, hash tables, design patterns (Prototype, Decorator, Observer, Command), etc.

---

## 4. Implementation Summary

| Step | Description |
|------|-------------|
| **Data generation** | GPT-4 generated 100 prompt/response pairs in the required format |
| **Training setup** | Google Colab, T4 GPU, 4-bit quantization (BitsAndBytes), LoRA (r=64, alpha=16) |
| **Training config** | 1 epoch, batch size 2, max_seq_length 512, warmup_steps 10 |
| **Inference** | Successfully run via Run Inference cell |

---

## 5. Challenges Encountered & Solutions

| Issue | Solution |
|-------|----------|
| `huggingface_hub`/`tokenizers` dependency conflicts | Unpinned package versions; `pip uninstall pyarrow` before reinstall |
| `pyarrow.lib.IpcReadOptions size changed` | Uninstall + reinstall pyarrow; **restart runtime** before imports |
| `group_by_length` deprecated | Removed from TrainingArguments |
| `evaluation_strategy` renamed | Replaced with `eval_strategy` |
| `dataset_text_field` moved | Migrated to SFTConfig; `max_seq_length` → `max_length` |
| `tokenizer` renamed | Replaced with `processing_class` in SFTTrainer |
| `KeyError: 'completion'` | Added `remove_columns=['prompt', 'response']` in dataset mapping |
| `warmup_ratio` deprecated | Replaced with `warmup_steps=10` |
| CUDA OOM during training | Reduced batch size to 2, max_seq_length 512, `torch.cuda.empty_cache()` |
| OOM when merging to Drive | Clear GPU memory; load base in 8-bit instead of FP16 |
| wandb login prompt | Set `report_to="none"` to skip |

---

## 6. Results & Inference

- **Run Inference cell** ran successfully.
- Model outputs are **well-structured** with:
  - Clear definitions
  - Step-by-step explanations
  - Code examples where relevant
  - Time/space complexity when applicable
- Output format is **self-explanatory** and suitable for interview preparation.
