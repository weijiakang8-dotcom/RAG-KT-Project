import torch
import torch.nn as nn


class RAG_DKT(nn.Module):
    """
    Retrieval-Augmented Deep Knowledge Tracing (RAG-KT) Architecture.
    
    This module integrates explicit pedagogical knowledge (retrieved via BM25) 
    with implicit student interaction sequences to address the lack of 
    interpretability in traditional DKT models.
    """
    def __init__(self, num_skills: int, interaction_dim: int, retrieved_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Interaction embedding layer representing the student's historical responses.
        # Dimension is num_skills * 2 to uniquely encode both correct (1) and incorrect (0) states.
        self.interaction_embed = nn.Embedding(num_skills * 2, interaction_dim)
        
        # Knowledge Fusion Layer: A linear projection that acts as the fusion mechanism, 
        # concatenating the implicit interaction embedding with the explicit RAG context vector.
        self.fusion_layer = nn.Linear(interaction_dim + retrieved_dim, hidden_dim)
        
        # Core State Update Module: Long Short-Term Memory (LSTM) network to capture 
        # the temporal decay and sequential dependencies of the student's knowledge state.
        self.lstm = nn.LSTM(input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True)
        
        # Predictive projection layer to output the final mastery probability.
        self.predict_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, interaction_seq: torch.Tensor, retrieved_seq: torch.Tensor):
        """
        Forward pass for the RAG-KT model.
        
        Args:
            interaction_seq (torch.Tensor): Tensor of shape (batch_size, seq_len) 
                                            containing chronological interaction IDs.
            retrieved_seq (torch.Tensor): Tensor of shape (batch_size, seq_len, retrieved_dim) 
                                          representing the embedded pedagogical text from the RAG module.
                                          
        Returns:
            torch.Tensor: Predicted mastery probabilities of shape (batch_size, seq_len).
        """
        # Step 1: Encode the implicit historical interactions
        x_embed = self.interaction_embed(interaction_seq)
        
        # Step 2: Knowledge Fusion via Concatenation
        # Mathematically aligns with the injection of exogenous variable \epsilon_t 
        # into the state transition function.
        fused_input = torch.cat((x_embed, retrieved_seq), dim=-1)
        fused_projected = torch.tanh(self.fusion_layer(fused_input))
        
        # Step 3: Temporal State Update
        # The hidden state h_t now represents a grounded knowledge state.
        lstm_out, _ = self.lstm(fused_projected)
        
        # Step 4: Mastery Prediction
        predictions = self.predict_layer(lstm_out)
        
        # Squeeze the final dimension to match the target label shape (batch_size, seq_len)
        return predictions.squeeze(-1)