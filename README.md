# Mark: A Task-Routed Python Coding Helper Built From Scratch

**Mark** is a small, custom-built AI model designed specifically to help with three everyday Python jobs from your terminal:

1. **Write** — turn a plain-English instruction into a Python function.
2. **Debug** — take broken Python code (and any error message) and fix it.
3. **Analyse** — read Python code and give a short quality review.

This project is built step by step as a mini project that may become a research paper, with a target finish date of **1 March 2027**.

---

## The Core Idea (In Plain English)

Most AI models are like **one giant worker** who does every single task using the whole building every time. That works, but it is expensive and slow for a small laptop or a free Google Colab GPU.

Mark tries a smarter layout: **one receptionist + three specialists**.

```text
Your prompt (no task label!)
        │
        ▼
┌────────────────────────────┐
│ 1. Token Embedding         │  Turns text into numbers
└────────────┬───────────────┘
             ▼
┌────────────────────────────┐
│ 2. Shared "Router" Layer   │  Reads the prompt once
└────────────┬───────────────┘
             ▼
┌────────────────────────────┐
│ 3. Tiny Router Decision    │  Looks at the LAST prompt token
└───────┬──────┬──────┬──────┘  and picks ONE specialist
        │      │      │
        ▼      ▼      ▼
    [Write] [Debug] [Analyse]   Each specialist is 8 layers deep
   (Exp 0) (Exp 1)  (Exp 2)     Only the chosen one runs!
        │      │      │
        └──────┼──────┘
               ▼
┌────────────────────────────┐
│ 4. Output Layer            │  Predicts the next piece of code/text
└────────────────────────────┘
```

### Why this is exciting
- **Fast and light:** Out of **298.6M** total learned numbers (parameters), Mark only switches on **118.3M** for any single request — roughly **40% of the model**.
- **No cheating:** We **never** put tags like `"debug:"` or `"write:"` inside the prompt fed to the model. The router has to figure out what the user wants purely from the request itself.
- **One decision per prompt:** The router chooses one specialist at the end of the prompt and sticks with that specialist for the entire reply.
- **Fair research comparison:** Later, we will compare three layouts with the **exact same data and training budget**, plus random routing:

| Design | Layout | Total Parameters | Active Per Prompt |
| --- | --- | ---: | ---: |
| **Design A** *(current default)* | 1 shared + 3 specialists × 8 layers | 298,638,336 (~298.6M) | 118,250,496 (~118.3M) |
| **Design B** | 13 shared + 3 specialists × 4 layers | 298,638,336 (~298.6M) | 208,444,416 (~208.4M) |
| **Design C** *(dense baseline)* | 25 shared layers, no specialists | 298,634,240 (~298.6M) | 298,634,240 (~298.6M) |

---

## Where the Project Stands Right Now

> **Honest snapshot:** Right now we have a working, tested model skeleton, a verified tokenizer check, and the data-pilot pipeline ready for Google Colab. **No model has been trained yet, and no large dataset or teacher-model run has been executed yet.**

| Phase | Dates | What It Covers | Status |
| --- | --- | --- | --- |
| **Phase 1** | 27–30 Dec | Repo, config, model architecture, tokenizer verification, unit tests | **Done** (`9f03029` / `7ce87ff`, 11/11 tests pass, tokenizer check pass) |
| **Phase 2** | 31 Dec – 10 Jan | Data cleaning, MBPP removal, dedup, 100M corpus, task datasets, bug injector, 300 router prompts | **In progress** — **100,000,801-token** full pretraining corpus built in Drive (`mark/data/full_100m`). Task dataset pilots (`write`, `debug`, `analyse`) + 300 router prompts ready for review. |
| **Phase 3** | 11–17 Jan | Training loop, checkpoint/resume test, tiny-batch overfit, router training | Planned (not started) |
| **Phase 4** | 18–31 Jan | Pretrain shared + expert 0 (`1 + 8`), generate distilled teacher data (after pretraining) | Planned (not started) |
| **Phase 5** | 1–21 Feb | Copy expert 0 → experts 1 & 2, fine-tune specialists, run A/B/C/random comparisons | Planned (not started) |
| **Phase 6** | 22–25 Feb | `mark` CLI (`ask`, `write`, `debug`, `analyse`), KV cache, debug loop, safe sandbox | Planned (not started) |
| **Phase 7** | 26 Feb – 1 Mar | Benchmarks, tables, confusion matrix, paper draft | Planned (not started) |

---

## What We Have Built So Far (File by File)

### Phase 1 — The Model Brain & Tokenizer Check
- **[config.yaml](config.yaml)** — Single place storing the model's size and layout (Design A by default). Changing just `shared_layers` and `expert_layers` switches between Designs A, B, and C without rewriting the model code.
- **[model.py](model.py)** — The actual PyTorch neural network (`Mark`), written cleanly from scratch:
  - Uses modern building blocks explained simply below (GQA, RoPE, RMSNorm, SwiGLU, no bias terms, tied input/output embeddings).
  - Includes `num_params()` and `active_params()` so we can always verify total vs. active size.
  - Includes `copy_experts()` so after general Python pretraining on Expert 0, we can clone its knowledge into Experts 1 and 2 as starting points.
  - Includes safety checks (`max_seq_len`, `prompt_end` bounds, attention divisibility).
  - Includes `loss_fn()`, which combines next-token prediction loss with `0.5 × routing loss` during router training.
- **[check_tokenizer.py](check_tokenizer.py)** — A health checker for your existing 16,384-token byte-level BPE tokenizer (`tokenizer.json`, stored on Google Drive and ignored by Git). We are **reusing** your tokenizer, not retraining it.
  - **Verified result on your actual `tokenizer.json`:**
    - Vocabulary size: **16,384** (matches config)
    - Special tokens `0–8`: **all matched** (`<|pad|>=0`, `<|unk|>=1`, `<|bos|>=2`, `<|eos|>=3`, `<|fim_prefix|>=4`, `<|fim_middle|>=5`, `<|fim_suffix|>=6`, `<|code|>=7`, `<|python|>=8`)
    - Checked 20 Python standard-library files: **0 round-trip failures**, **0 unknown tokens**, **3.74 characters per token**
    - Tabs, accented text, rupee symbol, emoji: **preserved perfectly**
    - Prompt format `<|bos|>### Request\n...\n### Response\n...<|eos|>`: **verified**
- **[test_model.py](test_model.py)** — **11 automated unit tests** (all passing on CPU):
  - `config.yaml` matches Design A defaults and head size is `64`.
  - Exact parameter ranges for Designs A, B, and C (total and active).
  - No bias parameters anywhere; router layers exist when experts are enabled.
  - **No peeking into the future** (changing later tokens never alters earlier predictions).
  - **Router cannot cheat from the answer** (changing tokens after `prompt_end` never alters the router's choice).
  - Dense Design C runs cleanly with `route=None`.
  - `copy_experts()` clones weights independently (editing Expert 1 does not alter Expert 0).
  - Mixed batches route each row to its own specialist and match running each row alone.
  - Right-padding tokens marked `-100` do not affect the loss.
  - Sequences longer than `max_seq_len` are rejected.
  - A tiny version of the model can memorize 3 examples and learn to route them to `[0, 1, 2]`.
- **[requirements.txt](requirements.txt)** — Core Python packages (`torch`, `tokenizers<1.0`, `pyyaml`, `pytest`).

### Phase 2 (Pilot Ready) — Collecting & Cleaning Clean Python Training Data
Your existing pretraining files (`pretrain_train.jsonl`, `pretrain_val.jsonl`, `corpus_manifest.json` on Drive) are too small on their own, so we are expanding to **at least 100M tokens** — starting safely with a **5M-token pilot** first.

### Pretraining Corpus Status (Phase 2A)
- **Full corpus built on Google Drive:** `MyDrive/mark/data/full_100m` — **`100,000,801` tokens** (recorded in [corpus_full_100m_manifest.json](corpus_full_100m_manifest.json); no data files are committed to Git).
- **Existing seed corpus path:** fixed in [colab_phase2_pilot.ipynb](colab_phase2_pilot.ipynb) to `M1_Training/raw_pretrain_v2`.
- **Important note for Phase 3 training:** The `.bin` files are written **source by source**, so the training dataloader **must sample random windows across the whole file** (never read sequentially without shuffling).

> The detailed per-source, split, dedup, license, and runtime breakdown lives in `full_manifest.json` on Drive and is left `null` in [corpus_full_100m_manifest.json](corpus_full_100m_manifest.json) until you share that file.

- **[prepare_corpus.py](prepare_corpus.py)** — A complete streaming data pipeline that:
  1. **Pulls from three sources** (with separate pilot budgets so every source gets tested):
     - Your existing corpus (`pretrain_train.jsonl` / `pretrain_val.jsonl`, pilot cap `1M` tokens).
     - `Nan-Do/code-search-net-python` (**Apache-2.0**, Python functions + docstrings, pilot cap `2M` tokens).
     - `bigcode/the-stack-dedup` (`data/python`, permissive GitHub Python files, pilot cap `2.5M` tokens — requires your Hugging Face token from **Colab Secrets**; never hardcoded, logged, or saved).
  2. **Filters out junk:** drops files that are too short/long, have giant single lines, are mostly symbols/data dumps, are auto-generated (like `_pb2.py`), contain fake special tokens (`<|bos|>`, `<|eos|>`, etc.), fail Python syntax parsing (`ast.parse` for code sources), or lack permissive licenses (`MIT`, `Apache-2.0`, `BSD`, `ISC`, `Unlicense`, `CC0-1.0`, etc.).
  3. **Removes benchmark leaks (MBPP decontamination):** loads **every split** of both `full` and `sanitized` `google-research-datasets/mbpp` (`cc-by-4.0`) and drops any document with an exact normalized match or **10-gram word/identifier overlap**. It saves match details to `pilot_mbpp_removed.jsonl` and prints **20 removed samples** so you can inspect whether the filter catches real leaks or harmless false positives.
  4. **Removes duplicates (two stages):**
     - *Exact duplicates:* strips trailing spaces/newlines and checks 64-bit hashes.
     - *Near duplicates:* uses a memory-light NumPy **MinHash LSH** sketch (`128` permutations, `16` bands × `8` rows, `5`-word shingles, `>= 0.80` similarity) to drop lightly edited copies while fitting comfortably in free-tier Colab RAM.
  5. **Splits cleanly by repository:** puts files from the same repo into the same split (**98% train / 1% val / 1% test**) so the model is not tested on sibling files it memorized during training.
  6. **Packs into fast training files:** wraps each document as `<|bos|>...<|eos|>`, saves JSONL records plus compact `uint16` `.bin` arrays, and writes `pilot_manifest.json` with token counts, every drop reason, license counts, observed column names, runtime, and a projected time for **100M tokens**.
  7. **Built-in safety gate:** defaults to `--mode pilot` (hard-capped at 10M tokens) and refuses `--mode full` unless you explicitly pass `--approved-full-run`.
- **[colab_phase2_pilot.ipynb](colab_phase2_pilot.ipynb)** — Ready-to-run Google Colab notebook that mounts Drive, clones this repo, reads `HF_TOKEN` strictly from **Colab Secrets**, inspects your existing `corpus_manifest.json` and first-row keys, runs the **5M-token pilot**, deletes the in-memory token variable, saves outputs to Drive, and prints the full report + 20 MBPP-removed samples.
- **[test_prepare_corpus.py](test_prepare_corpus.py)** — **7 local unit tests** (all passing in `0.52s`) testing quality filters, license checks, MBPP exact + 10-gram matching, exact + near dedup, repo-aware splitting, the `--mode full` safety lock, and an end-to-end run using your real `tokenizer.json`.
- **[requirements-data.txt](requirements-data.txt)** — Packages needed for data prep (`numpy`, `datasets`, `tokenizers<1.0`, `pyyaml`).

---

## Plain-English Glossary of Technical Terms Used

- **Token / Tokenizer (`tokenizer.json`):** Models do not read letters directly; they read pieces of words/code called *tokens* (represented as numbers from `0` to `16,383`). Ours compresses Python to about **3.74 characters per token** without losing tabs, emojis, or Unicode.
- **Parameter:** One tiny adjustable number inside the neural network that gets tuned during training. More active parameters usually mean smarter answers, but slower and heavier runs.
- **Pre-norm RMSNorm:** A lightweight step before each block that keeps internal numbers at a steady scale so training does not explode or vanish.
- **RoPE (`theta=10000`):** A clever math trick that encodes *where* each token sits in the file (word 1 vs. word 200) across a context window of up to **2,048 tokens**, without a separate position table.
- **Grouped-Query Attention (GQA: 16 heads, 4 KV heads):** Lets 16 "reading perspectives" share 4 sets of memory keys/values — nearly the same quality as full attention, using much less memory when generating code.
- **SwiGLU (`hidden=2816`):** A gated mini-network inside every transformer layer that decides which signals to amplify or mute.
- **Tied Embeddings:** The layer that turns input tokens into vectors and the final layer that turns vectors back into token probabilities share the exact same weight table (saving ~16.8M parameters).
- **MBPP Decontamination:** MBPP is a popular Python coding exam we plan to use later to grade Mark. Removing anything that overlaps MBPP from training data guarantees we measure real skill, not memorization.
- **MinHash LSH:** A fast fingerprinting trick to spot near-identical files (like the same function with one comment changed) without comparing every file to every other file.
- **Knowledge Distillation (KD):** Using a larger, already-smart open model as a *teacher* to produce practice answers for our smaller *student* model (Mark), keeping only answers verified by real checks.

---

## How We Plan to Train & Run Later (Phases 3–7)

### Training Order (on free-tier Google Colab T4)
All training runs will use AdamW, warmup + cosine learning-rate decay, FP16 mixed precision with loss scaling, gradient accumulation, gradient checkpointing, gradient clipping, and Drive checkpoints that resume cleanly after disconnects:
1. Pretrain the shared layer + Expert 0 (`1 + 8`) on the expanded Python corpus.
2. Train the router on mixed-task batches (`LM loss + 0.5 × routing loss`).
3. Copy Expert 0 into Experts 1 and 2.
4. Freeze the embedding (and tied output head), shared layer, and router; fine-tune each expert on its own task (`write`, `debug`, `analyse`).
5. Run sequence-level **Knowledge Distillation** (only after `1 + 8` pretraining finishes!).

### Approved Two-Stage KD Plan (For Phase 4 — Not Run Yet)
- **Teacher:** `Qwen2.5-Coder-7B-Instruct` in 4-bit on Colab T4.
- **Sequence-level only** (no logit matching because vocabularies differ).
- **Pilot first:** 100 samples per task (`write`, `debug`, `analyse`), saving to Drive every 50 samples, excluding MBPP overlap. Report pass rate, seconds per sample, and duplicate rate before choosing full size. **`analyse` is reported separately** because Python syntax checks do not apply to prose reviews.
- **Safe two-stage isolation:**
  - **Stage A (Colab T4):** Only *generates* candidate answers — **never runs** model-written code (since Colab with mounted Drive and `HF_TOKEN` cannot guarantee hard isolation).
  - **Stage B (Local Docker):** Verifies generated code inside a disposable container with **no network**, **no Drive mount**, **no `HF_TOKEN`**, read-only filesystem, memory/CPU/PID caps, and a **timeout on every single test run**.
- **Candidate `write` test dataset:** `TIGER-Lab/AceCode-87K` (dataset card declares `license: mit`, ~87K prompts with ~16 synthesized assert tests each; note questions are rewritten by GPT-4o-mini). `codeparrot/apps` (`MIT`, platform-authored stdin/stdout tests) is an optional companion source.

### Planned CLI (`mark`, Phase 6)
```text
mark ask "..."          # Router picks write / debug / analyse automatically
mark write "..."        # Forces Expert 0 (write)
mark debug file.py      # Forces Expert 1 (debug), loops run -> traceback+ruff -> fix (max 3 tries), shows diff
mark analyse file.py    # Forces Expert 2 (analyse)
```
Planned flags: `--checkpoint`, `--max-new-tokens`, `--temperature`, `--show-route`, plus a KV cache (tested to match uncached output) and never overwriting your file without confirmation.

---

## How to Run What Works Today

### 1. Run local checks (no GPU or internet needed)
```powershell
pip install -r requirements.txt
pip install -r requirements-data.txt

python -m pytest -v
python check_tokenizer.py tokenizer.json
```
*(Put your `tokenizer.json` in the repo root; `.gitignore` keeps it out of Git.)*

### 2. Run the Phase 2 5M-token pilot on Google Colab
1. Open [colab_phase2_pilot.ipynb](colab_phase2_pilot.ipynb) in Colab.
2. Add your Hugging Face token in **Colab Secrets** under the name `HF_TOKEN` (and make sure you accepted the `bigcode/the-stack-dedup` terms on Hugging Face).
3. Update `DRIVE_TOKENIZER`, `DRIVE_EXISTING_DIR`, and `DRIVE_OUT_DIR` to match your Drive folders.
4. Run all cells and **stop after the pilot** — review the token counts, removal stats, 100M-token time estimate, and the 20 MBPP-removed samples before approving the full run.

### Safety Note on Secrets
- `HF_TOKEN` lives **only** in Colab Secrets and in memory during streaming — it is never written into source files, notebooks, manifests, or Git.
- `tokenizer.json`, `data/`, `checkpoints/`, and `*.pt` are ignored via [.gitignore](.gitignore).

---

## Current Repository Layout
```text
mark/
├── .gitignore                # Ignores tokenizer.json, data/, checkpoints/, *.pt, caches
├── config.yaml               # Design A/B/C model settings
├── model.py                  # Mark task-routed Transformer + loss_fn
├── check_tokenizer.py        # Verifies vocab, special IDs 0-8, round-trips, prompt format
├── test_model.py             # 11 unit tests for model & routing
├── prepare_corpus.py         # Phase 2 streaming filter/MBPP/dedup/tokenize pipeline
├── colab_phase2_pilot.ipynb  # Colab runner for the 5M-token pilot
├── test_prepare_corpus.py    # 7 unit tests for the Phase 2 data pipeline
├── requirements.txt          # Core dependencies
├── requirements-data.txt     # Data pipeline dependencies
└── README.md                 # This guide
```

## Immediate Next Step
Run [colab_phase2_pilot.ipynb](colab_phase2_pilot.ipynb) in Colab, then share the printed pilot report and the 20 MBPP-removed samples so we can verify filtering quality and decide whether to launch the full 100M+ token corpus run.
