import json
import os

import numpy as np
import pandas as pd


def build_real_semantic_kb(csv_path, output_path):
    """
    Constructs a semantic knowledge base by extracting authentic mathematical concepts 
    from the raw ASSIST2009 dataset. Formats the data into pedagogical prompts 
    suitable for RAG-based Large Language Model encoding.
    """
    print(f"[{'='*50}]")
    print("[Data Processing] Constructing Real Semantic Knowledge Base from ASSIST2009...")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"[Error] Missing authentic dataset at: {csv_path}")
        
    # Read raw dataset and drop invalid generic skill names
    df = pd.read_csv(csv_path, encoding="ISO-8859-1", low_memory=False).dropna(subset=["skill_name"])
    
    # Extract strictly ordered unique skill IDs to align with DataLoaders
    q_list = np.unique(df["skill_name"].values)
    knowledge_corpus = []
    
    # Generate structured pedagogical descriptions for each mathematical concept
    for idx, skill_name in enumerate(q_list):
        clean_name = str(skill_name).strip()
        
        # Synthesize a robust pedagogical prompt for the LLM encoder
        text_chunk = (
            f"Mathematical Concept: {clean_name}. "
            f"This skill requires the student to deeply understand and apply the principles of {clean_name}. "
            f"It is mathematically related to its root domain in middle school mathematics. "
            f"Mastery involves recognizing the patterns of {clean_name} and avoiding common algebraic or arithmetic misconceptions associated with it."
        )
        
        document = {
            "skill_id": int(idx),
            "skill_name": clean_name,
            "pedagogical_text": text_chunk
        }
        knowledge_corpus.append(document)
        
    # Serialize the curated corpus to JSON for retrieval module consumption
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(knowledge_corpus, f, indent=4)
        
    print(f"[Success] Extracted {len(q_list)} authentic mathematical concepts.")
    print(f"[Success] Serialized semantic knowledge base exported to: {output_path}")
    print(f"[{'='*50}]")

if __name__ == "__main__":
    csv_file_path = os.path.join("data", "ASSIST2009", "skill_builder_data.csv")
    output_path = os.path.join("src", "rag_kt", "resources", "math_knowledge_base.json")
    build_real_semantic_kb(csv_path=csv_file_path, output_path=output_path)
    
