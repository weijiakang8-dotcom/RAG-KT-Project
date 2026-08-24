import os
import time
import warnings

import numpy as np
import torch

# Suppress warnings to maintain a clean academic benchmarking log
warnings.filterwarnings('ignore')
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from retriever import Knowledge_Retriever


def run_benchmark():
    """
    Executes a computational benchmark comparing the real-time LLM inference 
    bottleneck against the proposed O(1) Global Tensor Caching mechanism.
    """
    print(f"[{'='*50}]")
    print("[Benchmark] RAG Retrieval Module Acceleration Evaluation")
    print(f"[{'='*50}]")
    
    # 1. Initialize Semantic Retriever
    print("[Initialization] Loading MiniLM sentence transformer model...")
    retriever = Knowledge_Retriever(kb_path="math_knowledge_base.json")
    
    # 2. Generate synthetic interaction batch for stress testing
    batch_size = 32
    seq_len = 100
    print(f"[Simulation] Synthetic batch parameters: {batch_size} students, {seq_len} sequence length.")
    print(f"[Simulation] Total retrieval operations required: {batch_size * seq_len}...\n")
    
    fake_skill_ids = np.random.randint(0, 200, (batch_size, seq_len))
    fake_skill_tensor = torch.tensor(fake_skill_ids).long()

    # ==========================================
    # [LEGACY BASELINE] Real-time Encoding (Computational Bottleneck)
    # ==========================================
    print("[Phase 1/2] Executing legacy real-time inference baseline...")
    start_time_old = time.time()
    
    out_old = np.zeros((batch_size, seq_len, 384))
    for i in range(batch_size):
        for j in range(seq_len):
            skill_id = int(fake_skill_ids[i, j])
            text = retriever.id_to_text.get(skill_id, "Fallback text")
            # Severe Bottleneck: Repeatedly invoking the transformer model during the loop
            out_old[i, j] = retriever.encoder.encode(text) 
            
    old_duration = time.time() - start_time_old
    print(f"[Result] Legacy real-time retrieval duration: {old_duration:.4f} seconds.\n")

    # ==========================================
    # [PROPOSED ARCHITECTURE] O(1) Global Tensor Caching
    # ==========================================
    print("[Phase 2/2] Executing proposed O(1) global matrix caching architecture...")
    
    # Pre-computation phase (Executed only once prior to training loop)
    start_precompute = time.time()
    all_texts = [retriever.id_to_text.get(s, "Fallback") for s in range(200)]
    all_vectors = retriever.encoder.encode(all_texts)
    knowledge_matrix = torch.tensor(all_vectors)
    precompute_duration = time.time() - start_precompute
    print(f"  --> (Note: Initial pre-computation overhead: {precompute_duration:.4f} seconds. Executed strictly once.)")

    # In-training retrieval speed (Instantaneous mapping)
    start_time_new = time.time()
    
    # Core optimization: Utilizing PyTorch advanced indexing instead of a loop
    out_new = knowledge_matrix[fake_skill_tensor] 
    
    new_duration = time.time() - start_time_new
    print(f"[Result] Proposed O(1) retrieval duration: {new_duration:.6f} seconds.\n")

    # ==========================================
    # [EVALUATION METRICS]
    # ==========================================
    speedup = old_duration / new_duration
    print(f"[{'='*50}]")
    print("[Conclusion] Acceleration Ratio Computed.")
    print(f"Proposed Architecture achieves a computational speedup of approximately {speedup:.0f}x per batch!")
    print(f"[{'='*50}]")

if __name__ == "__main__":
    run_benchmark()