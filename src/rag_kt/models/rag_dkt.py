import os
import warnings

import numpy as np
import torch
from sklearn import metrics
from torch.nn import LSTM, Dropout, Embedding, Linear, Module
from torch.nn.functional import binary_cross_entropy, one_hot

from rag_kt.retriever import Knowledge_Retriever

# Suppress warnings to maintain a clean execution log during academic evaluations
warnings.filterwarnings('ignore')

class RAG_DKT(Module):
    """
    Retrieval-Augmented Generation Deep Knowledge Tracing (RAG-DKT)
    
    This class implements the proposed hybrid architecture that bridges the gap 
    between sequential modeling (DKT) and semantic prior knowledge (RAG).
    
    Key Innovations:
    1. Feature Dimensionality Balancing: Utilizes a Linear Projection layer to compress 
       high-dimensional semantic vectors (e.g., 384D from MiniLM) into a lower-dimensional 
       latent space, preventing them from overwhelming the sequential interaction features.
    2. Per-skill vector precomputation: the encoder is applied once per skill at the
       start of training and cached as a tensor; batches then only do a lookup.
       This is a standard precomputation optimization - no specific speedup factor
       is claimed in this repository.
    """
    def __init__(self, num_q, emb_size, hidden_size):
        super().__init__()
        # Hyperparameters for the neural architecture
        self.num_q = num_q
        self.emb_size = emb_size
        self.hidden_size = hidden_size
        self.retrieved_dim = 384 # Standard output dimension for MiniLM-L6-v2

        # Embedding layer for student interactions (Question ID + Response correctness)
        self.interaction_emb = Embedding(self.num_q * 2, self.emb_size)
        
        # [PROPOSED CONTRIBUTION] 
        # Linear projection layer to mitigate the "Feature Dominance" problem.
        # It maps the sparse 384D semantic text embeddings into the same dense 
        # continuous space as the interaction embeddings.
        self.knowledge_proj = Linear(self.retrieved_dim, self.emb_size)
        
        # Long Short-Term Memory (LSTM) layer for temporal sequence modeling
        # Input dimension is doubled to accommodate concatenated (Interaction + Semantic) features
        self.lstm_layer = LSTM(self.emb_size * 2, self.hidden_size, batch_first=True)
        
        # Fully connected layer to output mastery probabilities for all skills
        self.out_layer = Linear(self.hidden_size, self.num_q)
        
        # Dropout layer for regularization to prevent overfitting on small datasets
        self.dropout_layer = Dropout()

    def forward(self, q, r, retrieved_vectors):
        """
        Forward pass of the RAG-DKT model.
        Args:
            q: Tensor of question indices.
            r: Tensor of student responses (0 for incorrect, 1 for correct).
            retrieved_vectors: Pre-computed semantic text vectors from the LLM.
        """
        # Encode student interactions into a single index
        x = q + self.num_q * r
        inter_v = self.interaction_emb(x)
        
        # [PROPOSED CONTRIBUTION] 
        # Apply a non-linear ReLU activation to the projected knowledge vectors
        # to filter out negative semantic noise before feature fusion.
        proj_k = torch.relu(self.knowledge_proj(retrieved_vectors))
        
        # Concatenate sequential interaction features with prior semantic features
        fused_input = torch.cat([inter_v, proj_k], dim=-1)

        # Process the fused features through the recurrent temporal module
        h, _ = self.lstm_layer(fused_input)
        
        # Generate final predictions and apply Sigmoid to bound outputs between (0, 1)
        y = self.out_layer(h)
        y = torch.sigmoid(self.dropout_layer(y))
        return y

    def train_model(self, train_loader, test_loader, num_epochs, opt, ckpt_path):
        """
        Executes the training and evaluation loop, integrating the O(1) caching mechanism.
        """
        # Instantiate the semantic retriever component
        retriever = Knowledge_Retriever(kb_path="math_knowledge_base.json")
        device = next(self.parameters()).device
        
        # =====================================================================
        # [OPTIMIZATION] Per-skill semantic vector cache
        # =====================================================================
        print("[Optimization] Pre-computing per-skill semantic vectors...")
        all_skills = np.arange(self.num_q)
        
        # Map skill IDs to their corresponding pedagogical text explanations
        all_texts = [retriever.id_to_text.get(int(s), "General mathematical principle.") for s in all_skills]
        
        # Perform one-time bulk inference using the language model
        all_vectors = retriever.encoder.encode(all_texts) 
        
        # Pin the resulting matrix to device memory for fast lookup during training
        knowledge_matrix = torch.tensor(all_vectors, dtype=torch.float32).to(device)
        print("[Success] Vector matrix cached on device.")
        # =====================================================================

        aucs, loss_means = [], []
        max_auc = 0

        # Primary training loop across defined epochs
        for i in range(1, num_epochs + 1):
            loss_mean = []
            
            # Iterate through mini-batches in the training subset
            for data in train_loader:
                q, r, qshft, rshft, m = data
                self.train()
                
                # Fetch semantic vectors instantaneously via advanced tensor indexing
                retrieved_tensor = knowledge_matrix[q.long()] 
                
                # Forward pass: predict next-step mastery
                y = self(q.long(), r.long(), retrieved_tensor)
                y = (y * one_hot(qshft.long(), self.num_q)).sum(-1)
                
                # Apply sequence masking to ignore padded elements
                y = torch.masked_select(y, m)
                t = torch.masked_select(rshft, m)

                # Compute Binary Cross Entropy (BCE) Loss and perform backpropagation
                opt.zero_grad()
                loss = binary_cross_entropy(y, t)
                loss.backward()
                opt.step()
                
                loss_mean.append(loss.detach().cpu().numpy())

            # Evaluate model generalization on the unseen test subset
            with torch.no_grad():
                for data in test_loader:
                    q, r, qshft, rshft, m = data
                    self.eval()
                    
                    # Consistent caching mechanism applied during evaluation
                    retrieved_tensor_test = knowledge_matrix[q.long()]
                    y = self(q.long(), r.long(), retrieved_tensor_test)
                    y = (y * one_hot(qshft.long(), self.num_q)).sum(-1)
                    
                    y = torch.masked_select(y, m).detach().cpu()
                    t = torch.masked_select(rshft, m).detach().cpu()

                    # Calculate the Area Under the Receiver Operating Characteristic Curve (AUC)
                    auc = metrics.roc_auc_score(y_true=t.numpy(), y_score=y.numpy())
                    avg_loss = np.mean(loss_mean)
                    
                    print(f"Epoch: {i:02d} | Test AUC: {auc:.4f} | Train Loss: {avg_loss:.4f}")

                    # Implement Model Checkpointing: Save weights if validation AUC improves
                    if auc > max_auc:
                        torch.save(self.state_dict(), os.path.join(ckpt_path, "model.ckpt"))
                        max_auc = auc
                        
                    aucs.append(auc)
                    loss_means.append(avg_loss)
                    
        return aucs, loss_means
