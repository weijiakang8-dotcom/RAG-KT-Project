"""RAG-DKT: DKT with retrieval-augmented per-skill semantic features."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import LSTM, Dropout, Embedding, Linear, Module

from rag_kt.retriever import Knowledge_Retriever


class RAG_DKT(Module):
    """Sequential DKT baseline fused with per-skill semantic knowledge vectors.

    A 384-dim MiniLM vector per skill is projected into the embedding space,
    ReLU-activated, and concatenated with the interaction embedding before the
    LSTM. Vectors are precomputed once per training run (see
    :meth:`get_knowledge_matrix`); this is a standard precomputation, and no
    specific speedup factor is claimed.
    """

    def __init__(self, num_q: int, emb_size: int, hidden_size: int):
        super().__init__()
        self.num_q = num_q
        self.emb_size = emb_size
        self.hidden_size = hidden_size
        self.retrieved_dim = 384  # all-MiniLM-L6-v2 output dimension

        self.interaction_emb = Embedding(self.num_q * 2, self.emb_size)
        self.knowledge_proj = Linear(self.retrieved_dim, self.emb_size)
        self.lstm_layer = LSTM(
            self.emb_size * 2, self.hidden_size, batch_first=True
        )
        self.out_layer = Linear(self.hidden_size, self.num_q)
        self.dropout_layer = Dropout()

    def forward(
        self,
        q: torch.Tensor,
        r: torch.Tensor,
        retrieved_vectors: torch.Tensor,
    ) -> torch.Tensor:
        """Predict mastery probabilities with semantic priors.

        Args:
            q: question indices [batch, seq_len].
            r: response correctness [batch, seq_len].
            retrieved_vectors: per-skill vectors [batch, seq_len, 384].

        Returns:
            y: [batch, seq_len, num_q] probabilities.
        """

        x = q + self.num_q * r
        inter_v = self.interaction_emb(x)
        proj_k = torch.relu(self.knowledge_proj(retrieved_vectors))
        fused_input = torch.cat([inter_v, proj_k], dim=-1)

        h, _ = self.lstm_layer(fused_input)
        y = self.out_layer(h)
        y = torch.sigmoid(self.dropout_layer(y))
        return y

    def get_knowledge_matrix(self, device: torch.device) -> torch.Tensor:
        """Encode every skill once and return a cached lookup matrix.

        The knowledge base text is fetched from the packaged
        ``math_knowledge_base.json`` (or ``RAG_KT_KB_PATH``) and encoded with
        all-MiniLM-L6-v2 (downloaded from Hugging Face on first use).
        """

        retriever = Knowledge_Retriever()
        all_skills = np.arange(self.num_q)
        all_texts = [
            retriever.id_to_text.get(int(s), "General mathematical principle.")
            for s in all_skills
        ]
        all_vectors = retriever.encoder.encode(all_texts)
        return torch.tensor(all_vectors, dtype=torch.float32).to(device)
