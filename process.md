# Project Lifecycle: Philosopher-GPT

## Notebook Execution Order

Each phase is a self-contained `.ipynb` file under `notebooks/`.
Run them top-to-bottom; each notebook saves outputs consumed by the next.

---

## Phase 1: Data Engineering and Tokenization

### 01 — Data Exploration (`notebooks/01_data_exploration.ipynb`)
- [x] Load `sentences.csv`, inspect shape / dtypes / null values
- [x] Visualise sentence count and word-count distributions per author
- [x] Sample sentences per author (near-median length)
- [x] Detect OCR artifacts and quality issues (regex scan + control-char check)
- [x] Compare raw `.txt` files against CSV coverage
- [x] POS-tag heatmap for author style fingerprinting
- [x] Determine filtering thresholds: `word_count ∈ [5, 150]`

### 02 — Data Preprocessing (`notebooks/02_data_preprocessing.ipynb`)
- [x] Filter to 5 target authors; enforce word-count thresholds
- [x] Clean text: unicode NFC, control chars, page markers, OCR dashes, whitespace
- [x] Author tagging strategy: **prefix token** → `[NIETZSCHE] sentence text`
- [x] Stratified 90 / 5 / 5 train / val / test split
- [x] Save `data/processed/train.txt`, `val.txt`, `test.txt`
- [x] Save `data/processed/preprocessing_metadata.json`

### 03 — Tokenizer Training (`notebooks/03_tokenizer_training.ipynb`)
- [x] Train custom BPE tokenizer (HuggingFace `tokenizers`) on `train.txt`
- [x] Vocab size: **8 000**; special tokens: `[PAD]`, `[UNK]`, `[BOS]`, `[EOS]`, 5 author tokens
- [x] Encode / decode round-trip test for all authors
- [x] Token-length distribution analysis → recommended `context_length`
- [x] Philosophical vocabulary coverage check
- [x] Save `tokenizer/philosopher_bpe.json` and `tokenizer/tokenizer_metadata.json`

### 04 — Dataset and DataLoader (`notebooks/04_dataset_dataloader.ipynb`)
- [x] Pre-tokenise all splits into flat `torch.LongTensor` (tokenise once, reuse)
- [x] `PhilosopherDataset`: sliding window, `input_ids` / `target_ids` / `author_id`
- [x] `PhilosopherDataset.__init__` precomputes `self.sample_author_ids` (shape `n_samples`) for efficient sampler weight calculation
- [x] **Balanced sampling**: `WeightedRandomSampler` with inverse-frequency weights — Hume raw ~42% → ~20% per epoch
- [x] `DataLoader`: `batch_size=32`, `sampler=WeightedRandomSampler` (train), `num_workers=0` (Windows)
- [x] Author distribution verified: before/after cell confirms each author ≈ 20% in balanced loader
- [x] Batch shape verification `(B=32, T=256)`
- [x] Confirm target = input shifted by 1 (causal LM)
- [x] Export `models/dataset.py` with `build_loaders(balanced=False)` helper

---

## Phase 2A: Transformer Architecture

### 05 — Model Architecture (`notebooks/05_model_architecture.ipynb`)
- [x] `MultiHeadCausalAttention`: fused QKV, causal mask buffer, scaled dot-product
- [x] `FeedForward`: Linear → GELU → Linear (4× expansion)
- [x] `TransformerBlock`: Pre-LayerNorm, attention + FFN with residual connections
- [x] `AuthorEmbedding`: `n_authors → d_model`, added to token + positional embeddings
- [x] `PhilosopherGPT`: weight-tied LM head, GPT-2 weight init
- [x] Shape tests for every component; forward-pass smoke test
- [x] Causal mask leak check (logits at positions < T are invariant to future tokens)
- [x] Export `models/model.py`

**Nano config:** `d_model=384`, `n_heads=6`, `n_layers=6`, `context_length=256` → ~10 M params

---

## Phase 2B: RNN/LSTM Alternative Architecture

### 05_rnn — Model Architecture RNN (`notebooks/05_model_architecture_rnn.ipynb`)
- [x] `RNNConfig` dataclass: `d_model=384`, `n_layers=2`, `rnn_type='LSTM'`
- [x] `AuthorEmbedding`: identical to transformer version (architecture-agnostic)
- [x] `PhilosopherRNN`: `token_emb → (+author_emb) → dropout → nn.LSTM → LayerNorm → lm_head`
- [x] Weight-tied LM head (same trick as transformer)
- [x] `init_hidden()` helper: zero-state `(h0, c0)` on correct device
- [x] Causal property verified (naturally causal — no masking needed)
- [x] Shape tests; parameter breakdown (~3 M params vs ~10 M for transformer)
- [x] Export `models/model_rnn.py`

**Nano config:** `d_model=384`, `n_layers=2`, `context_length=256` → ~3 M params

---

## Phase 3A: Transformer Training

### 06 — Training Loop (`notebooks/06_training_loop.ipynb`)
- [x] Overfit test: 200 steps on 1 batch — confirms model can learn
- [x] `build_loaders(balanced=True)` — WeightedRandomSampler active
- [x] AdamW with separate weight-decay groups (no decay on biases / LayerNorm)
- [x] Cosine LR schedule with linear warmup (`warmup_steps=200`)
- [x] Mixed-precision training via `torch.cuda.amp` (disabled on CPU)
- [x] Gradient clipping at norm 1.0
- [x] Evaluate val loss every 100 steps; save best checkpoint to `checkpoints/best_model.pt`
- [x] Per-author validation loss tracking
- [x] Loss curves saved to `checkpoints/loss_curves.png`

---

## Phase 3B: RNN Training

### 06_rnn — Training Loop RNN (`notebooks/06_training_loop_rnn.ipynb`)
- [x] `build_loaders(balanced=True)` — same balanced sampler as transformer
- [x] Overfit test on 1 batch — confirms LSTM can learn
- [x] **Truncated BPTT**: hidden state detached between batches (`hidden.detach()`)
- [x] Hidden state reset at epoch boundary (when DataLoader exhausted)
- [x] AdamW with separate weight-decay groups (same strategy as transformer)
- [x] Cosine LR schedule with linear warmup
- [x] Mixed-precision via `torch.cuda.amp` (disabled on CPU)
- [x] Gradient clipping at norm 1.0
- [x] Evaluate val loss every 100 steps; save best checkpoint to `checkpoints/rnn_best_model.pt`
- [x] Loss curves saved to `checkpoints/rnn_loss_curves.png`

---

## Phase 4A: Transformer Generation and Evaluation

### 07 — Generation and Evaluation (`notebooks/07_generation_eval.ipynb`)
- [x] `generate()`: top-p nucleus sampling + temperature control (`torch.inference_mode`)
- [x] 5 samples per author seeded with `[AUTHOR] What is`
- [x] Temperature sensitivity demo (T=0.3 to T=1.2)
- [x] Author attribution test: TF-IDF + Logistic Regression classifier on generated text
- [x] Confusion matrix; Jaccard vocabulary overlap heatmap
- [x] Target: attribution accuracy > 60% (random baseline = 20%)

---

## Phase 4B: RNN Generation and Evaluation

### 07_rnn — Generation and Evaluation RNN (`notebooks/07_generation_eval_rnn.ipynb`)
- [x] Stateful `generate()`: carries LSTM hidden state between steps (O(d_model) memory)
- [x] Top-p nucleus sampling + temperature (same hyperparameters as transformer)
- [x] Author-conditional generation for all 5 philosophers
- [x] Temperature sensitivity sweep
- [x] Author attribution: TF-IDF + LR classifier trained on real text, tested on RNN-generated
- [x] Confusion matrix saved to `checkpoints/rnn_confusion_matrix.png`

---

## Phase 4C: Architecture Comparison

### 08 — Transformer vs RNN Comparison (`notebooks/08_transformer_vs_rnn_comparison.ipynb`)
- [x] Parameter count comparison (bar chart): ~10 M GPT vs ~3 M LSTM
- [x] Forward pass speed benchmark (CUDA-sync-aware, warmup + timed runs)
- [x] Computational complexity plots: O(T²) transformer vs O(T) LSTM
- [x] Context access visualization: attention grid vs hidden-state memory decay
- [x] 15-row comparison table (context, masking, parallelism, gradients, interpretability…)
- [x] What RNN misses vs transformer:
  - Long-range context (main answer) — hidden state is fixed-size bottleneck
  - Training parallelism — LSTM is sequential, cannot use GPU fully
  - Gradient flow — backprop through T steps, vanishing gradients possible
  - Interpretability — no attention maps
  - Scalability — hidden state bottleneck grows worse at larger d_model
- [x] What RNN does better: O(1) inference memory, streaming, fewer params

---

## Phase 5: API and Frontend (Pending)
- [ ] FastAPI `/generate` endpoint (POST)
- [ ] Streamlit UI: philosopher dropdown + temperature slider
- [ ] Dockerfile for API; Dockerfile for UI
- [ ] `docker-compose.yml` for local orchestration

## Phase 6: AWS Deployment (Pending)
- [ ] Push images to AWS ECR
- [ ] Launch EC2 G4dn instance; deploy via Docker Compose
- [ ] (Optional) GitHub Actions CI/CD pipeline