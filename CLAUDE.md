# Claude Code Strategy: Philosopher-GPT (From Scratch)

This document outlines the architectural standards and coding principles for the "Philosopher-GPT" project.

## Technology Stack
- **Core:** PyTorch — strictly `nn.Module` for all custom layers; no `nn.Transformer`.
- **Tokenization:** HuggingFace `tokenizers` library (BPE), vocab size 8 000.
- **Package manager:** `uv` — run `uv sync` to install all dependencies from `pyproject.toml`.
- **API:** FastAPI (async endpoints) — Phase 5, not yet implemented.
- **UI:** Streamlit (philosopher selector + temperature slider) — Phase 5, not yet implemented.
- **Environment:** Docker with NVIDIA Container Toolkit — Phase 5.
- **Cloud:** AWS EC2 G4dn/G5 — Phase 6.

## Project Layout
```
notebooks/          # Numbered .ipynb files — run in order
  01_data_exploration.ipynb
  02_data_preprocessing.ipynb
  03_tokenizer_training.ipynb
  04_dataset_dataloader.ipynb
  05_model_architecture.ipynb
  06_training_loop.ipynb
  07_generation_eval.ipynb

models/             # Python modules exported from notebooks
  model.py          # PhilosopherGPT, GPTConfig, all nn.Module subclasses
  dataset.py        # PhilosopherDataset, build_loaders()

data/
  sentences.csv     # Raw: 107k rows, 5 authors, POS features
  *.txt             # Raw corpus per philosopher
  processed/        # Output of notebook 02
    train.txt / val.txt / test.txt
    preprocessing_metadata.json

tokenizer/          # Output of notebook 03
  philosopher_bpe.json
  tokenizer_metadata.json

checkpoints/        # Output of notebook 06
  best_model.pt
  loss_curves.png
  per_author_loss.png
```

## Architectural Decisions (Implemented)

### Author-Conditional Generation
- **Strategy: Prefix token** — every sentence is prepended with `[NIETZSCHE]`, `[KANT]`, etc.
- Additionally, `AuthorEmbedding` (n_authors=5 → d_model) is added to the residual stream.
- Both mechanisms work together; prefix gives a hard syntactic signal, embedding gives a soft stylistic bias.

### Model — Nano Config
| Param | Value |
|-------|-------|
| d_model | 384 |
| n_heads | 6 |
| n_layers | 6 |
| context_length | 256 |
| vocab_size | 8 000 |
| dropout | 0.1 |
| ~params | ~10 M |

### Key Implementation Choices
- **Pre-LayerNorm** (not Post-LN): more stable training at this scale.
- **Weight tying**: `lm_head.weight = token_emb.weight` — reduces params, improves perplexity.
- **Fused QKV projection**: single `Linear(d_model, 3*d_model)` split into Q/K/V.
- **Causal mask as buffer**: `torch.tril` registered with `register_buffer` — moves with `.to(device)`.
- **GPT-2 init**: residual projections scaled by `1/sqrt(2*n_layers)`.
- **AdamW**: separate param groups — weight decay only on `dim >= 2` tensors (not biases/LN).
- **Cosine LR + warmup**: linear ramp to peak LR, then cosine decay to 10% of peak.
- **Mixed precision**: `torch.cuda.amp` on CUDA, disabled on CPU.

## Coding Standards
- All code and comments in **English**.
- Each notebook is self-contained and runnable top-to-bottom.
- Notebooks export reusable classes to `models/` Python modules.
- `num_workers=0` in all DataLoaders (Windows multiprocessing compatibility).
- Shape assertions after every major tensor operation.

## Optimization
- Top-p (nucleus) sampling + temperature in `generate()` (`torch.inference_mode`).
- Mixed precision via `torch.cuda.amp.GradScaler`.
- Gradient clipping: `max_norm=1.0`.