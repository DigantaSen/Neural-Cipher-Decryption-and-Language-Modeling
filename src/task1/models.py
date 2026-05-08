from __future__ import annotations

import math

import torch
import torch.nn as nn


class RNNCellScratch(nn.Module):
    """Elman RNN cell implemented from scratch (no nn.RNN).

    h_t = tanh(x_t @ W_ih^T + b_ih + h_{t-1} @ W_hh^T + b_hh)
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W_ih = nn.Parameter(torch.empty(hidden_size, input_size))
        self.W_hh = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.b_ih = nn.Parameter(torch.empty(hidden_size))
        self.b_hh = nn.Parameter(torch.empty(hidden_size))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for p in self.parameters():
            nn.init.uniform_(p, -stdv, stdv)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_size)
            h: (batch, hidden_size)
        Returns:
            h_new: (batch, hidden_size)
        """
        return torch.tanh(x @ self.W_ih.t() + self.b_ih + h @ self.W_hh.t() + self.b_hh)


class LSTMCellScratch(nn.Module):
    """LSTM cell implemented from scratch (no nn.LSTM / nn.LSTMCell).

    Gates:
        i = sigmoid(x @ W_ii^T + b_ii + h @ W_hi^T + b_hi)
        f = sigmoid(x @ W_if^T + b_if + h @ W_hf^T + b_hf)
        g = tanh  (x @ W_ig^T + b_ig + h @ W_hg^T + b_hg)
        o = sigmoid(x @ W_io^T + b_io + h @ W_ho^T + b_ho)
    State update:
        c_new = f * c + i * g
        h_new = o * tanh(c_new)
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Concatenated weight matrices for all four gates (i, f, g, o)
        self.W_ih = nn.Parameter(torch.empty(4 * hidden_size, input_size))
        self.W_hh = nn.Parameter(torch.empty(4 * hidden_size, hidden_size))
        self.b_ih = nn.Parameter(torch.empty(4 * hidden_size))
        self.b_hh = nn.Parameter(torch.empty(4 * hidden_size))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.hidden_size)
        for p in self.parameters():
            nn.init.uniform_(p, -stdv, stdv)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, input_size)
            h: (batch, hidden_size)
            c: (batch, hidden_size)
        Returns:
            h_new: (batch, hidden_size)
            c_new: (batch, hidden_size)
        """
        gates = x @ self.W_ih.t() + self.b_ih + h @ self.W_hh.t() + self.b_hh
        i, f, g, o = gates.chunk(4, dim=-1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class MultiLayerRNN(nn.Module):
    """Multi-layer RNN built from RNNCellScratch cells with inter-layer dropout."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first

        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            in_sz = input_size if layer == 0 else hidden_size
            self.cells.append(RNNCellScratch(in_sz, hidden_size))

        self.dropout = nn.Dropout(dropout) if dropout > 0 and num_layers > 1 else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_size) if batch_first else (seq_len, batch, input_size)
        Returns:
            output: same layout as x, with last dim = hidden_size
            h_n:    (num_layers, batch, hidden_size)
        """
        if self.batch_first:
            x = x.transpose(0, 1)  # -> (seq_len, batch, input_size)

        seq_len, batch, _ = x.shape
        device = x.device

        h = [torch.zeros(batch, self.hidden_size, device=device) for _ in range(self.num_layers)]
        outputs = []

        for t in range(seq_len):
            inp = x[t]
            for layer, cell in enumerate(self.cells):
                h[layer] = cell(inp, h[layer])
                inp = h[layer]
                if self.dropout is not None and layer < self.num_layers - 1:
                    inp = self.dropout(inp)
            outputs.append(inp)

        output = torch.stack(outputs, dim=0)  # (seq_len, batch, hidden)
        if self.batch_first:
            output = output.transpose(0, 1)  # -> (batch, seq_len, hidden)
        h_n = torch.stack(h, dim=0)  # (num_layers, batch, hidden)
        return output, h_n


class MultiLayerLSTM(nn.Module):
    """Multi-layer LSTM built from LSTMCellScratch cells with inter-layer dropout."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        batch_first: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first

        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            in_sz = input_size if layer == 0 else hidden_size
            self.cells.append(LSTMCellScratch(in_sz, hidden_size))

        self.dropout = nn.Dropout(dropout) if dropout > 0 and num_layers > 1 else None

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: (batch, seq_len, input_size) if batch_first else (seq_len, batch, input_size)
        Returns:
            output: same layout as x, with last dim = hidden_size
            (h_n, c_n): each (num_layers, batch, hidden_size)
        """
        if self.batch_first:
            x = x.transpose(0, 1)  # -> (seq_len, batch, input_size)

        seq_len, batch, _ = x.shape
        device = x.device

        h = [torch.zeros(batch, self.hidden_size, device=device) for _ in range(self.num_layers)]
        c = [torch.zeros(batch, self.hidden_size, device=device) for _ in range(self.num_layers)]
        outputs = []

        for t in range(seq_len):
            inp = x[t]
            for layer, cell in enumerate(self.cells):
                h[layer], c[layer] = cell(inp, h[layer], c[layer])
                inp = h[layer]
                if self.dropout is not None and layer < self.num_layers - 1:
                    inp = self.dropout(inp)
            outputs.append(inp)

        output = torch.stack(outputs, dim=0)  # (seq_len, batch, hidden)
        if self.batch_first:
            output = output.transpose(0, 1)  # -> (batch, seq_len, hidden)
        h_n = torch.stack(h, dim=0)  # (num_layers, batch, hidden)
        c_n = torch.stack(c, dim=0)  # (num_layers, batch, hidden)
        return output, (h_n, c_n)


class DigitToCharRNN(nn.Module):
    def __init__(
        self,
        in_vocab: int,
        out_vocab: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(in_vocab, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim * 2)
        self.rnn = MultiLayerRNN(
            embed_dim * 2,
            hidden_dim,
            num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        mid = hidden_dim // 2
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, out_vocab),
        )
        self.shortcut = nn.Linear(embed_dim * 2, out_vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)
        e_prev = torch.zeros_like(e)
        e_prev[:, 1:, :] = e[:, :-1, :]
        pair = self.input_norm(torch.cat([e_prev, e], dim=-1))
        rnn_out, _ = self.rnn(pair)
        rnn_out = self.norm(rnn_out)
        return self.proj(rnn_out) + self.shortcut(pair)


class DigitToCharLSTM(nn.Module):
    def __init__(
        self,
        in_vocab: int,
        out_vocab: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.emb = nn.Embedding(in_vocab, embed_dim)
        self.input_norm = nn.LayerNorm(embed_dim * 2)
        self.lstm = MultiLayerLSTM(
            embed_dim * 2,
            hidden_dim,
            num_layers,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        mid = hidden_dim // 2
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, out_vocab),
        )
        self.shortcut = nn.Linear(embed_dim * 2, out_vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)
        e_prev = torch.zeros_like(e)
        e_prev[:, 1:, :] = e[:, :-1, :]
        pair = self.input_norm(torch.cat([e_prev, e], dim=-1))
        lstm_out, _ = self.lstm(pair)
        lstm_out = self.norm(lstm_out)
        return self.proj(lstm_out) + self.shortcut(pair)
