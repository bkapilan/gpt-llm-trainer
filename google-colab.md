# Step-by-Step Guide: Fine-Tuning an LLM on Google Colab

## Recommendation: **Llama-2** (over GPT-3.5 Turbo)

| Factor | Llama-2 | GPT-3.5 Turbo |
|--------|---------|---------------|
| **Cost** | Free (runs on Colab GPU) | Paid (OpenAI API for training + inference) |
| **Control** | Full control, save locally/Drive | Model hosted by OpenAI |
| **Learning** | See full pipeline (LoRA, quantization) | API-only, black-box training |
| **Colab fit** | Native—uses T4 GPU with 4-bit quantization | Colab only triggers API calls |

**Use case:** **Tech Interview Answer Assistant** — A model that takes technical interview questions and returns structured, concise answers with definitions, key points, code examples when relevant, and complexity analysis.

---

## Use Case Prompt (Copy This)

```
A model that acts as a technical interview answer assistant. Given a technical interview question (e.g., algorithms, system design, programming concepts, or frameworks), it responds with a concise, well-structured answer that includes: (1) a clear definition or key concept, (2) main points or step-by-step explanation, (3) a brief code example when relevant, and (4) time/space complexity when applicable. The tone should be confident and professional, suitable for someone preparing for software engineering interviews.
```

---

## Step-by-Step Guide

### Step 1: Open the Notebook in Google Colab

1. Go to [Google Colab](https://colab.research.google.com)
2. Open the LLaMA 2 notebook: `One_Prompt___Fine_Tuned_LLaMA_2.ipynb` (or upload it from this repo)
3. Alternatively, use the Colab link from the README

### Step 2: Enable GPU

1. **Runtime** → **Change runtime type**
2. Set **Hardware accelerator** to **T4 GPU** (or A100 if available)
3. Click **Save**

### Step 3: Set Your Use Case Prompt

In the first code cell (the one with `prompt`, `temperature`, `number_of_examples`), set:

```python
prompt = "A model that acts as a technical interview answer assistant. Given a technical interview question (e.g., algorithms, system design, programming concepts, or frameworks), it responds with a concise, well-structured answer that includes: (1) a clear definition or key concept, (2) main points or step-by-step explanation, (3) a brief code example when relevant, and (4) time/space complexity when applicable. The tone should be confident and professional, suitable for someone preparing for software engineering interviews."
temperature = 0.4   # Lower = more precise (good for technical content)
number_of_examples = 100   # Start with 100; increase to 200+ for better quality
```

### Step 4: Add Your OpenAI API Key

1. Get an API key from [OpenAI Platform](https://platform.openai.com/api-keys)
2. In the data generation cell, replace:
   ```python
   openai.api_key = "YOUR KEY HERE"
   ```
   with your actual key (or use Colab secrets for security)

### Step 5: Generate the Dataset

1. Run the cell that installs `openai`: `!pip install openai`
2. Run the `generate_example` loop cell — this uses GPT-4 to create prompt/response pairs
3. Wait for all examples to generate (≈5–15 min for 100 examples)

### Step 6: Generate the System Message

1. Run the `generate_system_message` cell
2. Check the output; re-run if you want a different system prompt

### Step 7: Parse and Prepare Data

1. Run the cell that parses examples into a DataFrame (`prompts` and `responses`)
2. Run the cell that splits into `train.jsonl` and `test.jsonl` (90/10 split)

### Step 8: Install Training Dependencies

Run the install cell:

```python
!pip install -q -U pyarrow
!pip install -q -U transformers accelerate peft bitsandbytes trl datasets
```

**Important:** Restart the runtime (**Runtime → Restart session**) after the install, then run the imports cell. This avoids the `pyarrow.lib.IpcReadOptions size changed` binary incompatibility error.

### Step 9: Define Hyperparameters (Optional)

In the hyperparameters cell, you can adjust:

- `model_name`: `"NousResearch/llama-2-7b-chat-hf"` (default)
- `num_train_epochs`: 1 is usually enough
- `per_device_train_batch_size`: 4 (reduce to 2 if you run out of memory)

### Step 10: Train the Model

1. Run the **Load Datasets and Train** cell
2. Training typically takes **30–90 minutes** on a T4 GPU
3. Watch the loss; it should decrease over time

### Step 11: Test the Model

Run the inference cell with a sample prompt, e.g.:

```python
prompt = f"[INST] <<SYS>>\n{system_message}\n<</SYS>>\n\nExplain the difference between a stack and a queue. [/INST]"
```

### Step 12: Save to Google Drive (Optional)

1. Run the cell that mounts Google Drive: `drive.mount('/content/drive')`
2. Run the merge-and-save cell to save the fine-tuned model to Drive
3. Use the path: `/content/drive/MyDrive/llama-2-7b-tech-interview` (or your preferred name)

### Step 13: Load and Use Later

To reuse the model in a new session:

1. Mount Drive and load from your saved path
2. Run inference with your test questions

---

## Quick Reference: Cell Execution Order

| Order | What to Run |
|-------|-------------|
| 1 | Set prompt, temperature, number_of_examples |
| 2 | `pip install openai` |
| 3 | Generate examples loop |
| 4 | Generate system message |
| 5 | Parse to DataFrame → train/test split |
| 6 | `pip install` (accelerate, peft, bitsandbytes, transformers, trl) |
| 7 | Load datasets + train |
| 8 | Run inference (test) |
| 9 | Merge + save to Drive (optional) |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `pyarrow.lib.IpcReadOptions size changed` / binary incompatibility | Run install cell (`pip uninstall -y pyarrow` + reinstall), then **Runtime → Restart session**. Run imports cell only after restart. |
| `huggingface_hub`/`tokenizers` conflicting dependencies | Use unpinned install: `!pip install -q -U transformers accelerate peft bitsandbytes trl datasets` |
| `ModuleNotFoundError: No module named 'datasets'` | Add `datasets` to the pip install (see Step 8) |
| `TrainingArguments got an unexpected keyword argument 'group_by_length'` | Remove `group_by_length` from TrainingArguments (deprecated in newer transformers) |
| `TrainingArguments got an unexpected keyword argument 'evaluation_strategy'` | Replace `evaluation_strategy` with `eval_strategy` (renamed in transformers 4.41+) |
| `SFTTrainer got an unexpected keyword argument 'dataset_text_field'` | Use `SFTConfig` instead of `TrainingArguments` and pass `dataset_text_field`, `max_length`, `packing` to SFTConfig. Remove them from SFTTrainer. |
| `SFTConfig got an unexpected keyword argument 'max_seq_length'` | Use `max_length` instead of `max_seq_length` in SFTConfig (TRL 0.29.0+). |
| `SFTTrainer got an unexpected keyword argument 'tokenizer'` | Use `processing_class=tokenizer` instead of `tokenizer=` (renamed in TRL 0.12+). |
| `KeyError: 'completion'` | Remove `prompt` and `response` columns when mapping to `text` format: `remove_columns=['prompt', 'response']` in `.map()`. SFTTrainer detects prompt-completion format if both columns exist. |
| `warmup_ratio is deprecated` | Replace `warmup_ratio` with `warmup_steps` (e.g. `warmup_steps=10`) |
| `Out of memory` / `CUDA out of memory` | **Restart runtime** first to clear GPU. Then: set `per_device_train_batch_size=2` (or 1), `max_seq_length=512`, and run only the training cell. The notebook now includes `torch.cuda.empty_cache()` and `low_cpu_mem_usage=True` to help. |
| OOM when merging/saving to Drive | The merge cell now clears GPU memory and loads the base model in 8-bit (not FP16) to fit on T4. If it still fails, save only the adapter: `trainer.model.save_pretrained(model_path)` (merge later on a machine with more RAM). |
| `OpenAI API error` | Check API key, billing, and rate limits |
| Slow training | Use A100 GPU if available; otherwise T4 is fine |
| Poor output quality | Increase `number_of_examples` to 150–200 and re-run data generation |

---

## Sample Test Prompts (Tech Interview Use Case)

- "Explain the difference between REST and GraphQL."
- "How would you implement a LRU cache?"
- "What is the time complexity of merge sort and why?"
- "Describe the CAP theorem and its implications."
