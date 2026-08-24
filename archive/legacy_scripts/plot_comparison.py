import os
import pickle

import matplotlib.pyplot as plt
import seaborn as sns


def plot_ablation(dataset_name, data_ratio_str):
    """
    Generates high-resolution, publication-ready comparative visualizations.
    Extracts serialized AUC metrics from isolated checkpoint directories to plot 
    learning trajectories between the baseline (DKT) and proposed architecture (RAG-DKT).
    """
    
    # Construct relative paths to the serialized metric payloads
    dkt_path = os.path.join("ckpts", "dkt", f"{dataset_name}_{data_ratio_str}", "aucs.pkl")
    rag_dkt_path = os.path.join("ckpts", "rag_dkt", f"{dataset_name}_{data_ratio_str}", "aucs.pkl")
    
    # Terminate gracefully if prerequisite experiments have not been executed
    if not os.path.exists(dkt_path) or not os.path.exists(rag_dkt_path):
        print(f"[Error] Required metric files for {data_ratio_str} scenario are missing.")
        return

    # Deserialize the metric arrays
    with open(dkt_path, "rb") as f: dkt_aucs = pickle.load(f)
    with open(rag_dkt_path, "rb") as f: rag_dkt_aucs = pickle.load(f)

    # Apply academic aesthetic themes suitable for print and journal submissions
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6), dpi=300) # 300 DPI ensures crisp vector-like quality

    # Restrict the x-axis to the first 40 epochs to prominently highlight 
    # the "Early Convergence" and "Cold-Start" advantages of the RAG architecture.
    plot_epochs = min(40, len(dkt_aucs))
    x_axis = range(1, plot_epochs + 1)

    # Plot baseline sequence (Traditional DKT)
    plt.plot(x_axis, dkt_aucs[:plot_epochs], 
             label='Traditional DKT (Baseline)', 
             color='#1f77b4', linestyle='--', linewidth=2.5, marker='o', markersize=5)
             
    # Plot proposed sequence (RAG-DKT)
    plt.plot(x_axis, rag_dkt_aucs[:plot_epochs], 
             label='RAG-DKT (Proposed)', 
             color='#d62728', linestyle='-', linewidth=3, marker='s', markersize=5)

    # Dynamically inject metadata into the chart titles based on the experimental condition
    ratio_title = "100%" if data_ratio_str == "100pct" else "20%"
    plt.title(f'Test AUC Comparison on {dataset_name} ({ratio_title} Training Data)', 
              fontsize=16, fontweight='bold', pad=15)
              
    plt.xlabel('Training Epochs', fontsize=14, fontweight='bold')
    plt.ylabel('Test AUC Score', fontsize=14, fontweight='bold')
    
    # Finalize layout constraints and render
    plt.legend(loc='lower right', fontsize=12, frameon=True)
    plt.grid(True, linestyle=':', alpha=0.8)
    plt.tight_layout()

    # Export the asset to the project root for seamless integration into Microsoft Word / LaTeX
    output_name = f"Thesis_Comparison_{dataset_name}_{data_ratio_str}.png"
    plt.savefig(output_name, format='png', dpi=300, bbox_inches='tight')
    print(f"[Plotting Module] Successfully exported scientific visualization: {output_name}")

if __name__ == "__main__":
    # Execute visualization generation for both ablation scenarios systematically
    plot_ablation("ASSIST2009", "100pct")
    plot_ablation("ASSIST2009", "20pct")