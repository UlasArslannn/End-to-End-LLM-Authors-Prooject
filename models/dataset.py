"""
models/dataset.py
Philosopher-GPT — Dataset and DataLoader utilities.
Exported from notebooks/04_dataset_dataloader.ipynb.
"""

import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tokenizers import Tokenizer


class PhilosopherDataset(Dataset):
    """
    Sliding-window dataset over a flat token sequence.

    Each sample:
      input_ids  : tokens[i : i + context_length]        shape (T,)
      target_ids : tokens[i+1 : i + context_length + 1]  shape (T,)
      author_id  : scalar int — majority-vote author in this window

    sample_author_ids (shape: n_samples) is precomputed for use with
    WeightedRandomSampler in build_loaders(balanced=True).
    """

    def __init__(self, token_ids: torch.Tensor, author_ids: torch.Tensor,
                 context_length: int = 256):
        self.token_ids      = token_ids
        self.author_ids     = author_ids
        self.context_length = context_length
        self.n_samples      = len(token_ids) - context_length
        if self.n_samples <= 0:
            raise ValueError('Token sequence shorter than context_length.')

        # Precompute per-window author IDs for WeightedRandomSampler.
        self.sample_author_ids = torch.stack([
            torch.mode(self.author_ids[i : i + self.context_length]).values
            for i in range(self.n_samples)
        ])

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict:
        input_ids      = self.token_ids[idx : idx + self.context_length]
        target_ids     = self.token_ids[idx + 1 : idx + self.context_length + 1]
        window_authors = self.author_ids[idx : idx + self.context_length]
        author_id      = torch.mode(window_authors).values
        return {"input_ids": input_ids, "target_ids": target_ids, "author_id": author_id}


def build_loaders(
    processed_dir,
    tokenizer_dir,
    context_length: int  = 256,
    batch_size: int      = 32,
    balanced: bool       = False,
):
    """
    Tokenise all splits and return (train_loader, val_loader, test_loader).

    Args:
        balanced: If True, applies WeightedRandomSampler on the train loader
                  so each author is sampled with equal frequency.
                  Minority authors (Aristotle, Kant) are oversampled with
                  replacement; no data is discarded.
    """
    processed_dir = Path(processed_dir)
    tokenizer_dir = Path(tokenizer_dir)

    with open(processed_dir / "preprocessing_metadata.json") as f:
        preproc_meta = json.load(f)
    with open(tokenizer_dir / "tokenizer_metadata.json") as f:
        tok_meta = json.load(f)

    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "philosopher_bpe.json"))
    bos_id    = tok_meta["special_token_ids"]["[BOS]"]
    eos_id    = tok_meta["special_token_ids"]["[EOS]"]

    author_tok_map = {
        v: i for i, (k, v) in enumerate(preproc_meta["author_tokens"].items())
    }

    def _tokenise(path):
        ids, auths = [], []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                aid  = author_tok_map.get(line.split()[0], 0)
                toks = [bos_id] + tokenizer.encode(line).ids + [eos_id]
                ids.extend(toks)
                auths.extend([aid] * len(toks))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(auths, dtype=torch.long)

    loaders = []
    for fname, is_train in [("train.txt", True), ("val.txt", False), ("test.txt", False)]:
        toks, auths = _tokenise(processed_dir / fname)
        ds = PhilosopherDataset(toks, auths, context_length)

        if is_train and balanced:
            author_list    = ds.sample_author_ids.tolist()
            class_counts   = Counter(author_list)
            sample_weights = [1.0 / class_counts[a] for a in author_list]
            sampler = WeightedRandomSampler(sample_weights, len(ds), replacement=True)
            dl = DataLoader(ds, batch_size=batch_size, sampler=sampler,
                            num_workers=0, pin_memory=True, drop_last=True)
        else:
            dl = DataLoader(ds, batch_size=batch_size,
                            shuffle=is_train, num_workers=0,
                            pin_memory=True, drop_last=is_train)

        loaders.append(dl)

    return tuple(loaders)  # (train_loader, val_loader, test_loader)