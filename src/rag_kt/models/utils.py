import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


def match_seq_len(q_seqs, r_seqs, seq_len, pad_val=-1):
    """
    Standardizes variable-length student sequences into uniform blocks.
    
    Args:
        q_seqs (list): List of variable-length question (Knowledge Component) sequences.
        r_seqs (list): List of variable-length response (Correct/Incorrect) sequences.
        seq_len (int): The target uniform sequence length defined in hyperparameter config.
        pad_val (int): The arbitrary value used to pad short sequences (default: -1).

    Returns:
        tuple: (processed_q_seqs, processed_r_seqs) 
               Segmented and padded sequences ready for neural ingestion.
    """
    proc_q_seqs = []
    proc_r_seqs = []

    for q_seq, r_seq in zip(q_seqs, r_seqs, strict=False):
        i = 0
        # Segment sequences that are significantly longer than the target length
        while i + seq_len + 1 < len(q_seq):
            proc_q_seqs.append(q_seq[i:i + seq_len + 1])
            proc_r_seqs.append(r_seq[i:i + seq_len + 1])
            i += seq_len + 1

        # Pad the final segment to ensure uniform tensor dimensions
        proc_q_seqs.append(
            np.concatenate([
                q_seq[i:],
                np.array([pad_val] * (i + seq_len + 1 - len(q_seq)))
            ])
        )
        proc_r_seqs.append(
            np.concatenate([
                r_seq[i:],
                np.array([pad_val] * (i + seq_len + 1 - len(q_seq)))
            ])
        )

    return proc_q_seqs, proc_r_seqs


def collate_fn(batch, pad_val=-1):
    """
    Batch processing function designed for torch.utils.data.DataLoader.
    Transforms variable-length numpy arrays into uniform PyTorch computation graphs.

    Returns:
        q_seqs (Tensor): Question ID sequences [batch_size, max_seq_len]
        r_seqs (Tensor): Response sequences [batch_size, max_seq_len]
        qshft_seqs (Tensor): Right-shifted Question ID sequences (Target for next-step prediction)
        rshft_seqs (Tensor): Right-shifted Response sequences
        mask_seqs (Tensor): Boolean mask indicating active vs padded timestamps
    """
    q_seqs = []
    r_seqs = []
    qshft_seqs = []
    rshft_seqs = []

    # Iterate through the dynamically sampled batch
    for q_seq, r_seq in batch:
        # Utilize modern PyTorch tensor instantiation to avert deprecation warnings
        q_seqs.append(torch.tensor(q_seq[:-1], dtype=torch.float32))
        r_seqs.append(torch.tensor(r_seq[:-1], dtype=torch.float32))
        qshft_seqs.append(torch.tensor(q_seq[1:], dtype=torch.float32))
        rshft_seqs.append(torch.tensor(r_seq[1:], dtype=torch.float32))

    # Pad sequences to create rectangular matrices for efficient GPU parallelization
    q_seqs = pad_sequence(q_seqs, batch_first=True, padding_value=pad_val)
    r_seqs = pad_sequence(r_seqs, batch_first=True, padding_value=pad_val)
    qshft_seqs = pad_sequence(qshft_seqs, batch_first=True, padding_value=pad_val)
    rshft_seqs = pad_sequence(rshft_seqs, batch_first=True, padding_value=pad_val)

    # Generate a boolean matrix to mask loss computation on padded timesteps
    mask_seqs = (q_seqs != pad_val) * (qshft_seqs != pad_val)

    # Apply masking to zero-out invalid sequence steps
    q_seqs, r_seqs, qshft_seqs, rshft_seqs = \
        q_seqs * mask_seqs, r_seqs * mask_seqs, qshft_seqs * mask_seqs, rshft_seqs * mask_seqs

    return q_seqs, r_seqs, qshft_seqs, rshft_seqs, mask_seqs
