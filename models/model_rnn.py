"""
PhilosopherRNN -- LSTM-based author-conditional language model.
Exported from notebooks/05_model_architecture_rnn.ipynb.

Architecture: token_emb -> (+author_emb) -> dropout -> LSTM -> LayerNorm -> lm_head
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class RNNConfig:
    vocab_size: int = 8_000
    n_authors: int = 5
    d_model: int = 384
    n_layers: int = 2
    dropout: float = 0.1
    rnn_type: str = 'LSTM'
    use_author_emb: bool = True
    bias: bool = True


class AuthorEmbedding(nn.Module):
    def __init__(self, n_authors: int, d_model: int):
        super().__init__()
        self.emb = nn.Embedding(n_authors, d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)

    def forward(self, author_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(author_ids).unsqueeze(1)


class PhilosopherRNN(nn.Module):
    def __init__(self, cfg: RNNConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.author_emb = AuthorEmbedding(cfg.n_authors, cfg.d_model) if cfg.use_author_emb else None
        self.input_dropout = nn.Dropout(cfg.dropout)
        rnn_class = nn.LSTM if cfg.rnn_type == 'LSTM' else nn.GRU
        self.rnn = rnn_class(
            input_size=cfg.d_model, hidden_size=cfg.d_model, num_layers=cfg.n_layers,
            batch_first=True, dropout=cfg.dropout if cfg.n_layers > 1 else 0.0, bias=cfg.bias,
        )
        self.ln = nn.LayerNorm(cfg.d_model)
        self.output_dropout = nn.Dropout(cfg.dropout)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, author_ids, hidden=None):
        B, T = input_ids.shape
        x = self.token_emb(input_ids)
        if self.author_emb is not None:
            x = x + self.author_emb(author_ids)
        x = self.input_dropout(x)
        rnn_out, hidden = self.rnn(x, hidden)
        rnn_out = self.ln(rnn_out)
        rnn_out = self.output_dropout(rnn_out)
        logits = self.lm_head(rnn_out)
        return logits, hidden

    def init_hidden(self, batch_size, device):
        h0 = torch.zeros(self.cfg.n_layers, batch_size, self.cfg.d_model, device=device)
        if self.cfg.rnn_type == 'LSTM':
            return (h0, torch.zeros_like(h0))
        return h0

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


def compute_loss(logits, targets):
    B, T, V = logits.shape
    return F.cross_entropy(logits.view(B*T, V), targets.view(B*T), ignore_index=-1)
