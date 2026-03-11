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
  05_model_architecture.ipynb       # Transformer (GPT)
  05_model_architecture_rnn.ipynb   # RNN/LSTM alternative
  06_training_loop.ipynb            # Transformer training
  06_training_loop_rnn.ipynb        # RNN training
  07_generation_eval.ipynb          # Transformer generation & eval
  07_generation_eval_rnn.ipynb      # RNN generation & eval
  08_transformer_vs_rnn_comparison.ipynb  # Side-by-side comparison

models/             # Python modules exported from notebooks
  model.py          # PhilosopherGPT, GPTConfig, all nn.Module subclasses
  model_rnn.py      # PhilosopherRNN, RNNConfig (exported from 05_rnn)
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

checkpoints/        # Output of notebooks 06 and 06_rnn
  best_model.pt             # Transformer best checkpoint
  loss_curves.png
  per_author_loss.png
  rnn_best_model.pt         # RNN best checkpoint
  rnn_loss_curves.png
  rnn_overfit_test.png
  rnn_confusion_matrix.png
  comparison_params.png         # From notebook 08
  comparison_complexity.png
  comparison_context_access.png
  comparison_table.png
```

## Architectural Decisions (Implemented)

### Class Imbalance — Balanced Sampling
- **Problem**: `hume.txt` (171k lines) is 4–5× larger than `aristotle.txt` (36k lines), causing Hume to dominate ~42% of training windows.
- **Solution**: `WeightedRandomSampler` in `build_loaders(balanced=True)` — inverse-frequency weights per author, minority authors oversampled with replacement. No data is discarded.
- **Where implemented**: `models/dataset.py` → `build_loaders(balanced=True)`; called in notebooks 06 and 06_rnn.
- **Effect**: Each author appears at ~20% frequency per epoch (vs raw 42/18/17/12/9%).
- `PhilosopherDataset` precomputes `self.sample_author_ids` (shape `n_samples`) in `__init__` for efficient weight calculation.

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

### Key Implementation Choices (Transformer)
- **Pre-LayerNorm** (not Post-LN): more stable training at this scale.
- **Weight tying**: `lm_head.weight = token_emb.weight` — reduces params, improves perplexity.
- **Fused QKV projection**: single `Linear(d_model, 3*d_model)` split into Q/K/V.
- **Causal mask as buffer**: `torch.tril` registered with `register_buffer` — moves with `.to(device)`.
- **GPT-2 init**: residual projections scaled by `1/sqrt(2*n_layers)`.
- **AdamW**: separate param groups — weight decay only on `dim >= 2` tensors (not biases/LN).
- **Cosine LR + warmup**: linear ramp to peak LR, then cosine decay to 10% of peak.
- **Mixed precision**: `torch.cuda.amp` on CUDA, disabled on CPU.

### RNN Alternative (PhilosopherRNN) — Nano Config
| Param | Value |
|-------|-------|
| d_model | 384 (same as GPT for fair comparison) |
| n_layers | 2 (stacked LSTM) |
| rnn_type | LSTM (or GRU) |
| context_length | 256 (sliding window, same dataset) |
| vocab_size | 8 000 |
| dropout | 0.1 |
| ~params | ~3 M |

### Key Implementation Choices (RNN)
- **`nn.LSTM` with `batch_first=True`**: input/output `(B, T, d_model)`.
- **Truncated BPTT**: hidden state detached between batches (`hidden.detach()`) — prevents memory explosion.
- **No causal masking needed**: RNNs are naturally causal (sequential left-to-right).
- **No positional embeddings**: order is implicit in recurrence.
- **Same weight tying**: `lm_head.weight = token_emb.weight`.
- **Same author conditioning**: prefix token + `AuthorEmbedding` added before LSTM input.
- **Hidden state reset** at epoch boundaries (when DataLoader is exhausted).
- **`init_hidden()`** helper creates zero-state `(h0, c0)` on the correct device.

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