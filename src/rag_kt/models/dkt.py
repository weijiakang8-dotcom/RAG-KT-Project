"""Deep Knowledge Tracing (DKT) baseline.

Architecture derived from hcnoh/knowledge-tracing-collection-pytorch (MIT);
see docs/ATTRIBUTION.md. Training/evaluation now lives in
``rag_kt.experiment`` so every model shares the same reproducible protocol.
"""

from __future__ import annotations

import torch
from torch.nn import LSTM, Dropout, Embedding, Linear, Module


class DKT(Module):
    """DKT: an LSTM over question/response interaction embeddings.

    Args:
        num_q: number of unique knowledge components (skills).
        emb_size: interaction embedding dimension.
        hidden_size: LSTM hidden dimension.
    """

    def __init__(self, num_q: int, emb_size: int, hidden_size: int):
        super().__init__()
        self.num_q = num_q
        self.emb_size = emb_size
        self.hidden_size = hidden_size

        self.interaction_emb = Embedding(self.num_q * 2, self.emb_size)
        self.lstm_layer = LSTM(self.emb_size, self.hidden_size, batch_first=True)
        self.out_layer = Linear(self.hidden_size, self.num_q)
        self.dropout_layer = Dropout()

    def forward(self, q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Predict mastery probabilities for all skills at every timestep.

        Args:
            q: question indices [batch, seq_len].
            r: response correctness [batch, seq_len].

        Returns:
            y: [batch, seq_len, num_q] probabilities.
        """

        x = q + self.num_q * r
        h, _ = self.lstm_layer(self.interaction_emb(x))
        y = self.out_layer(h)
        y = self.dropout_layer(y)
        return torch.sigmoid(y)
