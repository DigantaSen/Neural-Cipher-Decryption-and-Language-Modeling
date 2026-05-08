from __future__ import annotations

import torch
import torch.nn as nn


class SSMLayer(nn.Module):
    """State Space Layer using a vectorized parallel scan."""

    def __init__(self, d_model: int, d_state: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.log_neg_A = nn.Parameter(torch.randn(d_state) * 0.1 - 2.0)
        self.B = nn.Linear(d_model, d_state, bias=False)
        self.C = nn.Linear(d_state, d_model, bias=False)
        self.D = nn.Parameter(torch.ones(d_model))
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len, _ = x.shape
        decay = torch.exp(-torch.exp(self.log_neg_A))

        b_proj = self.B(x)

        t_idx = torch.arange(seq_len, device=x.device, dtype=x.dtype)
        decay_pows = decay.unsqueeze(0) ** t_idx.unsqueeze(1)
        inv_pows = 1.0 / decay_pows.clamp(min=1e-6)

        b_norm = b_proj * inv_pows.unsqueeze(0)
        csum = torch.cumsum(b_norm, dim=1)
        h = csum * decay_pows.unsqueeze(0)

        y = self.C(h) + self.D * x
        return self.drop(self.norm(y))


class SSMBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ssm = SSMLayer(d_model, d_state, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ssm(x)
        x = x + self.ffn(self.norm2(x))
        return x


class SSMLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, d_state: int, num_layers: int, dropout: float, pad_id: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([SSMBlock(embed_dim, d_state, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim)
        self.out = nn.Linear(embed_dim, vocab_size, bias=False)
        self.out.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.emb(x))
        for layer in self.layers:
            h = layer(h)
        return self.out(self.norm(h))


class BiLSTMMLM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, dropout: float, pad_id: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, vocab_size),
        )
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head[-1].bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.emb(x))
        h, _ = self.lstm(h)
        h = self.norm(h)
        return self.head(h)
