import argparse
import json
import os
import pickle
import random
import warnings
from pathlib import Path

import torch
from torch.optim import SGD, Adam
from torch.utils.data import DataLoader, Subset, random_split

from rag_kt.data_loaders.assist2009 import ASSIST2009
from rag_kt.models.dkt import DKT

# Import the core architectural models
from rag_kt.models.rag_dkt import RAG_DKT
from rag_kt.models.utils import collate_fn

# Suppress non-critical warnings to ensure terminal output is clean for audit logging
warnings.filterwarnings('ignore', category=FutureWarning)

DEFAULT_CONFIG = (
    Path(__file__).resolve().parent / "resources" / "configs" / "assist2009.json"
)


def main(model_name, dataset_name, data_ratio, quick=False, max_users=None, config_path=None):
    """
    Orchestrates the end-to-end experimental pipeline.
    This includes dataset provisioning, model instantiation, ablation study logic 
    (data sparsity simulation), and the central training/evaluation loop.
    """
    
    # =========================================================================
    # SYSTEM INITIALIZATION & DIRECTORY MANAGEMENT
    # =========================================================================
    # Construct isolated checkpoint directories to prevent cross-contamination
    # between full-data baselines and sparse-data ablation experiments.
    ckpt_root = os.environ.get("RAG_KT_CKPT_ROOT", "ckpts")
    os.makedirs(ckpt_root, exist_ok=True)

    ckpt_path = os.path.join(ckpt_root, model_name)
    os.makedirs(ckpt_path, exist_ok=True)

    # Naming convention reflects the sparsity ratio (e.g., ASSIST2009_20pct)
    dataset_folder_name = f"{dataset_name}_{int(data_ratio * 100)}pct"
    ckpt_path = os.path.join(ckpt_path, dataset_folder_name)
    os.makedirs(ckpt_path, exist_ok=True)

    # Load experimental hyperparameters from a centralized JSON configuration
    # ensuring reproducibility across different execution runs.
    resolved_config = Path(config_path or os.environ.get("RAG_KT_CONFIG") or DEFAULT_CONFIG)
    with open(resolved_config) as f:
        config = json.load(f)
        model_config = config[model_name]
        train_config = config["train_config"]

    batch_size = train_config["batch_size"]
    num_epochs = train_config["num_epochs"]
    train_ratio = train_config["train_ratio"]
    learning_rate = train_config["learning_rate"]
    optimizer_type = train_config["optimizer"]  
    seq_len = train_config["seq_len"]

    if quick:
        num_epochs = 1
        print("[Quick] Smoke mode: 1 epoch only.")

    # =========================================================================
    # DATASET PROVISIONING
    # =========================================================================
    print(f"\n[{'='*50}]")
    print(f"[Phase 1] Initializing Dataset: {dataset_name}")
    # Instantiate the data loader, converting raw interaction logs into PyTorch tensors
    dataset = ASSIST2009(seq_len, max_users=max_users)
    if max_users:
        print(f"[Info] Restricted dataset to first {max_users} users for quick runs.")
    print("[Success] Dataset processed and loaded into memory.")

    # Request hardware acceleration via CUDA if an NVIDIA GPU is present
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # ARCHITECTURE INSTANTIATION
    # =========================================================================
    print(f"[Phase 2] Instantiating Neural Architecture: {model_name.upper()}")
    if model_name == "dkt":
        model = DKT(dataset.num_q, **model_config).to(device)
    elif model_name == "rag_dkt":
        model = RAG_DKT(dataset.num_q, **model_config).to(device)
    else:
        raise ValueError(f"Fatal Error: Architecture {model_name} is undefined.")

    # Establish a rigid Train/Test split. The test set remains completely unseen 
    # during training to provide an unbiased evaluation of model generalization.
    train_size = int(len(dataset) * train_ratio)
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

    # =========================================================================
    # [THESIS CONTRIBUTION] DYNAMIC DATA SPARSITY SIMULATION (ABLATION STUDY)
    # =========================================================================
    # This block artificially truncates the training dataset to simulate the 
    # "Cold-Start" problem prevalent in real-world educational deployments.
    if data_ratio < 1.0:
        print(f"\n[Warning] Executing Data Sparsity Ablation Study! Retaining only {int(data_ratio*100)}% of training data.")
        subset_length = int(len(train_dataset) * data_ratio)
        indices = list(range(len(train_dataset)))
        
        # CRITICAL VALIDITY MEASURE: Hard-code the random seed to ensure that 
        # both DKT and RAG-DKT models are trained on the exact same arbitrary subset.
        random.seed(42) 
        random.shuffle(indices)
        
        active_train_dataset = Subset(train_dataset, indices[:subset_length])
    else:
        print("\n[Info] Utilizing 100% full training dataset for baseline robustness alignment.")
        active_train_dataset = train_dataset

    # Construct the PyTorch DataLoaders with sequence padding strategies
    train_loader = DataLoader(active_train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=test_size, shuffle=False, collate_fn=collate_fn)

    # =========================================================================
    # OPTIMIZATION & EXECUTION LOOP
    # =========================================================================
    print("[Phase 3] Commencing Training Loop using Backpropagation...")
    
    # Initialize the specific stochastic optimization algorithm (Adam or SGD)
    if optimizer_type == "sgd":
        opt = SGD(model.parameters(), learning_rate, momentum=0.9) 
    else:
        opt = Adam(model.parameters(), learning_rate)

    # Delegate the execution to the model's internal training routine
    aucs, loss_means = model.train_model(train_loader, test_loader, num_epochs, opt, ckpt_path)

    # Serialize and export the evaluation metrics (AUC) for thesis visualization
    with open(os.path.join(ckpt_path, "aucs.pkl"), "wb") as f:
        pickle.dump(aucs, f)

    print(f"[{'='*50}]\n")
    return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Academic Framework for Interpretable Knowledge Tracing")
    parser.add_argument("--model_name", type=str, default="dkt", choices=["dkt", "rag_dkt"], help="Target neural architecture.")
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009", choices=["ASSIST2009"], help="Benchmark dataset.")
    parser.add_argument("--data_ratio", type=float, default=1.0, help="Sparsity coefficient (e.g., 0.2 for 20% data).")
    parser.add_argument("--quick", action="store_true", help="Run a single epoch (smoke mode).")
    parser.add_argument("--max-users", type=int, default=None, help="Restrict to the first N users.")
    parser.add_argument("--config", type=Path, default=None, help="Override config JSON path.")
    args = parser.parse_args()
    
    main(
        args.model_name,
        args.dataset_name,
        args.data_ratio,
        quick=args.quick,
        max_users=args.max_users,
        config_path=args.config,
    )
