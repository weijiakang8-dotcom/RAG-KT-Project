# Enhanced Knowledge Tracing with Retrieval-Augmented Generation (RAG-KT)

## 📌 Overview
This repository contains the official PyTorch implementation of the **RAG-KT** architecture. It integrates a lexical retriever (BM25) and a semantic encoder (all-MiniLM-L6-v2) with a sequential Deep Knowledge Tracing baseline. 

A paramount engineering feature of this repository is the **$O(1)$ Global Tensor Caching mechanism**, which eliminates the real-time LLM inference bottleneck, achieving a ~48,000x computational speedup during dynamic training. It also includes comprehensive ablation testing for the sparse-data "Cold-Start" dilemma.

## 📂 Repository Structure
- `models/`: Contains the baseline (`dkt.py`) and the proposed architecture (`rag_dkt.py`).
- `data_loaders/`: Contains `assist2009.py` for chronological sequence parsing and formatting.
- `retriever.py`: The hybrid dynamic retrieval pipeline.
- `build_knowledge_base.py`: Synthesizes the domain proxy corpus from raw dataset logs.
- `speed_test.py`: Algorithmic latency benchmarking script.
- `test_convergence.py` & `plot_comparison.py`: Evaluation metrics and visualization generation.
- `generate_report.py`: Human-in-the-Loop (HITL) simulated diagnostic dashboard.
- `config.json`: Centralized hyperparameter configurations.

## 🚀 Setup and Execution Pipeline

To guarantee flawless replication of the experiments documented in the thesis, please execute the following pipeline strictly in chronological order:

### 1. Environment Initialization
Ensure you are in the project root directory. Install all required dependencies:
```bash
pip install -r requirements.txt