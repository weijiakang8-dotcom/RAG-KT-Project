import os
import warnings

import numpy as np
import torch
from sklearn import metrics
from torch.nn import LSTM, Dropout, Embedding, Linear, Module
from torch.nn.functional import binary_cross_entropy, one_hot

warnings.filterwarnings('ignore', category=UserWarning)

class DKT(Module):
    """
    Deep Knowledge Tracing (DKT) Baseline Architecture.
    
    Serves as the primary ablation baseline to evaluate the impact of the 
    Retrieval-Augmented Generation (RAG) module.
    
    Args:
        num_q (int): The total number of unique knowledge components (KCs).
        emb_size (int): The dimensionality of the interaction embedding vectors.
        hidden_size (int): The capacity of the LSTM hidden state.
    """
    def __init__(self, num_q, emb_size, hidden_size):
        super().__init__()
        self.num_q = num_q
        self.emb_size = emb_size
        self.hidden_size = hidden_size

        self.interaction_emb = Embedding(self.num_q * 2, self.emb_size)
        self.lstm_layer = LSTM(
            self.emb_size, self.hidden_size, batch_first=True
        )
        self.out_layer = Linear(self.hidden_size, self.num_q)
        self.dropout_layer = Dropout()

    def forward(self, q, r):
        """
        Args:
            q (Tensor): Question sequence tensor [batch_size, seq_len].
            r (Tensor): Response sequence tensor [batch_size, seq_len].
            
        Returns:
            y (Tensor): Predicted mastery probabilities for all skills.
        """
        x = q + self.num_q * r

        h, _ = self.lstm_layer(self.interaction_emb(x))
        y = self.out_layer(h)
        y = self.dropout_layer(y)
        y = torch.sigmoid(y)

        return y

    def train_model(self, train_loader, test_loader, num_epochs, opt, ckpt_path):
        """
        Standard training execution loop for the baseline model.
        """
        aucs = []
        loss_means = []
        max_auc = 0

        for i in range(1, num_epochs + 1):
            loss_mean = []

            for data in train_loader:
                q, r, qshft, rshft, m = data
                self.train()

                y = self(q.long(), r.long())
                y = (y * one_hot(qshft.long(), self.num_q)).sum(-1)

                y = torch.masked_select(y, m)
                t = torch.masked_select(rshft, m)

                opt.zero_grad()
                loss = binary_cross_entropy(y, t)
                loss.backward()
                opt.step()

                loss_mean.append(loss.detach().cpu().numpy())

            with torch.no_grad():
                for data in test_loader:
                    q, r, qshft, rshft, m = data
                    self.eval()

                    y = self(q.long(), r.long())
                    y = (y * one_hot(qshft.long(), self.num_q)).sum(-1)

                    y = torch.masked_select(y, m).detach().cpu()
                    t = torch.masked_select(rshft, m).detach().cpu()

                    auc = metrics.roc_auc_score(y_true=t.numpy(), y_score=y.numpy())
                    avg_loss = np.mean(loss_mean)

                    print(f"Epoch: {i:02d} | Test AUC: {auc:.4f} | Train Loss: {avg_loss:.4f}")

                    if auc > max_auc:
                        torch.save(self.state_dict(), os.path.join(ckpt_path, "model.ckpt"))
                        max_auc = auc

                    aucs.append(auc)
                    loss_means.append(avg_loss)

        return aucs, loss_means
