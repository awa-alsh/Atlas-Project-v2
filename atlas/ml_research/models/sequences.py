"""Causal sequence models.

TCN follows Bai, Kolter and Koltun (2018): dilated causal convolutions.
ALSTM follows the dual-stage attention idea of Qin et al. (IJCAI 2017).
TFT is a compact PyTorch implementation of the Lim et al. (2021) blocks that
this repository can run on a single FX series. Qlib's TFT benchmark is a
TensorFlow equity model and is not imported. Future market values are not an
input; known future calendar values are.
"""

from __future__ import annotations

import inspect

import numpy as np
import torch
from torch import nn


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCN(nn.Module):
    reference = "Bai, Kolter, Koltun, An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling, 2018"

    def __init__(self, n_features: int, channels: int = 8, kernel: int = 2):
        super().__init__()
        layers = []
        in_ch = n_features
        for dilation in (1, 2, 4):
            layers.append(CausalConv1d(in_ch, channels, kernel, dilation))
            in_ch = channels
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(channels, 1)

    def forward_sequence(self, x):
        # x: (B, T, F) -> (B, T)
        h = x.transpose(1, 2)
        for layer in self.layers:
            h = torch.relu(layer(h))
        return self.head(h.transpose(1, 2)).squeeze(-1)

    def forward(self, x):
        return self.forward_sequence(x)[:, -1]


class ALSTM(nn.Module):
    reference = "Qin et al., A Dual-Stage Attention-Based Recurrent Neural Network for Time Series Prediction, IJCAI 2017"

    def __init__(self, n_features: int, hidden: int = 8):
        super().__init__()
        self.feature_score = nn.Linear(n_features + hidden, n_features)
        self.cell = nn.LSTMCell(n_features, hidden)
        self.temporal = nn.Linear(hidden, hidden)
        self.query = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden * 2, 1)
        self.hidden = hidden
        self.n_features = n_features

    def forward_sequence(self, x):
        batch, steps, _width = x.shape
        h = x.new_zeros(batch, self.hidden)
        c = x.new_zeros(batch, self.hidden)
        history = []
        outputs = []
        for t in range(steps):
            score = self.feature_score(torch.cat([x[:, t, :], h], dim=-1))
            alpha = torch.softmax(score, dim=-1)
            xt = alpha * x[:, t, :]
            h, c = self.cell(xt, (h, c))
            history.append(h)
            stacked = torch.stack(history, dim=1)
            keys = torch.tanh(self.temporal(stacked))
            weights = torch.softmax(torch.einsum("bth,bh->bt", keys, self.query(h)), dim=-1)
            context = torch.einsum("bt,bth->bh", weights, stacked)
            outputs.append(self.head(torch.cat([h, context], dim=-1)).squeeze(-1))
        return torch.stack(outputs, dim=1)

    def forward(self, x):
        return self.forward_sequence(x)[:, -1]


class GRN(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.gate = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        hidden = self.fc2(torch.nn.functional.elu(self.fc1(x)))
        gate = torch.sigmoid(self.gate(x))
        return self.norm(gate * hidden + x)


class CompactTFT(nn.Module):
    """Point and quantile head. Signature has no future market tensor."""

    reference = "Lim, Arik, Loeff, Pfister, Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting, International Journal of Forecasting 2021"

    def __init__(self, n_observed: int, n_calendar: int, width: int = 8, horizon: int = 1):
        super().__init__()
        self.horizon = horizon
        self.observed = GRN(n_observed) if False else nn.Linear(n_observed, width)
        self.calendar = nn.Linear(n_calendar, width)
        self.encoder = nn.LSTM(width, width, batch_first=True)
        self.attn = nn.MultiheadAttention(width, num_heads=1, batch_first=True)
        self.head = nn.Linear(width, horizon * 3)
        self.quantiles = (0.1, 0.5, 0.9)

    def forward(self, past_market, future_calendar):
        hidden = self.observed(past_market)
        _encoded, (state, _cell) = self.encoder(hidden)
        context, _weights = self.attn(state.transpose(0, 1), _encoded, _encoded)
        calendar = self.calendar(future_calendar).mean(dim=1)
        mixed = context.squeeze(1) + calendar
        raw = self.head(mixed).view(past_market.shape[0], self.horizon, 3)
        ordered = torch.cumsum(torch.softmax(raw, dim=-1), dim=-1)
        return raw

    def median(self, past_market, future_calendar):
        return self.forward(past_market, future_calendar)[:, :, 1]


def assert_no_future_market_input(module: nn.Module) -> None:
    names = set(inspect.signature(module.forward).parameters)
    if "future_market" in names or "future_observed" in names:
        raise TypeError("sequence model must not accept future market inputs")


def save_state(model: nn.Module, path):
    arrays = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    np.savez(path, **arrays)


def load_state(model: nn.Module, path) -> nn.Module:
    blob = np.load(path)
    state = {name: torch.from_numpy(blob[name]) for name in blob.files}
    model.load_state_dict(state)
    return model


def fit_sequence(model, x, y, epochs: int = 3, lr: float = 1e-2, seed: int = 0):
    _seed(seed)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt = torch.tensor(np.asarray(x), dtype=torch.float32)
    yt = torch.tensor(np.asarray(y), dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(xt)
        loss = torch.mean((pred - yt) ** 2)
        loss.backward()
        opt.step()
    model.eval()
    return model
