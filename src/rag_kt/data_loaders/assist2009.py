import os
import pickle
import warnings

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from rag_kt.models.utils import match_seq_len

# Suppress pandas DtypeWarnings for clean execution logs
warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)

DATASET_DIR = "data/ASSIST2009/"

class ASSIST2009(Dataset):
    """
    Data Loader for the ASSISTments 2009-2010 skill builder dataset.
    Handles data ingestion, sequence parsing, caching, and preprocessing.
    """
    def __init__(self, seq_len, dataset_dir=None, max_users=None) -> None:
        super().__init__()
        self.dataset_dir = dataset_dir or os.environ.get("RAG_KT_DATA_DIR") or DATASET_DIR
        self.max_users = max_users
        self.dataset_path = os.path.join(self.dataset_dir, "skill_builder_data.csv")

        # Load cached sequences if they exist to significantly reduce initialization time
        if os.path.exists(os.path.join(self.dataset_dir, "q_seqs.pkl")):
            with open(os.path.join(self.dataset_dir, "q_seqs.pkl"), "rb") as f:
                self.q_seqs = pickle.load(f)
            with open(os.path.join(self.dataset_dir, "r_seqs.pkl"), "rb") as f:
                self.r_seqs = pickle.load(f)
            with open(os.path.join(self.dataset_dir, "q_list.pkl"), "rb") as f:
                self.q_list = pickle.load(f)
            with open(os.path.join(self.dataset_dir, "u_list.pkl"), "rb") as f:
                self.u_list = pickle.load(f)
            with open(os.path.join(self.dataset_dir, "q2idx.pkl"), "rb") as f:
                self.q2idx = pickle.load(f)
            with open(os.path.join(self.dataset_dir, "u2idx.pkl"), "rb") as f:
                self.u2idx = pickle.load(f)
            if self.max_users:
                self.q_seqs = self.q_seqs[: self.max_users]
                self.r_seqs = self.r_seqs[: self.max_users]
                self.u_list = self.u_list[: self.max_users]
        else:
            # If cache is missing, trigger the full preprocessing pipeline
            self.q_seqs, self.r_seqs, self.q_list, self.u_list, self.q2idx, \
                self.u2idx = self.preprocess(max_users=self.max_users)

        self.num_u = self.u_list.shape[0]
        self.num_q = self.q_list.shape[0]

        # Truncate or pad sequences to match the specific model sequence length
        if seq_len:
            self.q_seqs, self.r_seqs = match_seq_len(self.q_seqs, self.r_seqs, seq_len)

        self.len = len(self.q_seqs)

    def __getitem__(self, index):
        """Retrieves a single student's interaction sequence."""
        return self.q_seqs[index], self.r_seqs[index]

    def __len__(self):
        """Returns the total number of valid sequences in the dataset."""
        return self.len

    def preprocess(self, max_users=None):
        """
        Processes raw CSV data into structured temporal sequences.
        Utilizes ISO-8859-1 encoding and low_memory=False to prevent legacy CSV decoding errors.
        """
        # Load raw interaction logs with robust encoding handling
        df = pd.read_csv(
            self.dataset_path, 
            encoding="ISO-8859-1", 
            low_memory=False
        ).dropna(subset=["skill_name"])\
         .drop_duplicates(subset=["order_id", "skill_name"])\
         .sort_values(by=["order_id"])

        # Extract unique users and computational knowledge concepts (skills)
        u_list = np.unique(df["user_id"].values)
        if max_users:
            u_list = u_list[:max_users]
            df = df[df["user_id"].isin(u_list)]
        q_list = np.unique(df["skill_name"].values)

        # Construct lookup dictionaries for continuous index mapping
        u2idx = {u: idx for idx, u in enumerate(u_list)}
        q2idx = {q: idx for idx, q in enumerate(q_list)}

        q_seqs = []
        r_seqs = []

        # Group chronologically ordered interactions by user
        for u in u_list:
            df_u = df[df["user_id"] == u]
            q_seq = np.array([q2idx[q] for q in df_u["skill_name"]])
            r_seq = df_u["correct"].values

            q_seqs.append(q_seq)
            r_seqs.append(r_seq)

        # Persist the processed tensors to local storage for subsequent runs
        with open(os.path.join(self.dataset_dir, "q_seqs.pkl"), "wb") as f:
            pickle.dump(q_seqs, f)
        with open(os.path.join(self.dataset_dir, "r_seqs.pkl"), "wb") as f:
            pickle.dump(r_seqs, f)
        with open(os.path.join(self.dataset_dir, "q_list.pkl"), "wb") as f:
            pickle.dump(q_list, f)
        with open(os.path.join(self.dataset_dir, "u_list.pkl"), "wb") as f:
            pickle.dump(u_list, f)
        with open(os.path.join(self.dataset_dir, "q2idx.pkl"), "wb") as f:
            pickle.dump(q2idx, f)
        with open(os.path.join(self.dataset_dir, "u2idx.pkl"), "wb") as f:
            pickle.dump(u2idx, f)

        return q_seqs, r_seqs, q_list, u_list, q2idx, u2idx
