import json
import os


def generate_synthetic_knowledge_base(skill_mapping_dict, output_path):
    """
    I design this function to construct a synthetic domain knowledge base 
    that will later support my Retrieval-Augmented Generation (RAG) module.

    Instead of relying on external knowledge sources (e.g., textbooks or APIs),
    I generate structured pedagogical content directly from the skills extracted 
    from the ASSISTments dataset.

    This ensures:
    - Full control over the knowledge representation
    - Reproducibility (important for academic evaluation)
    - Alignment with the dataset used in my Knowledge Tracing model

    Args:
        skill_mapping_dict (dict): 
            A dictionary mapping each skill name to a unique integer ID.
            Example: {"Fractions": 1, "Algebra": 2}
            
        output_path (str): 
            The file path where the generated knowledge base will be saved 
            in JSON format.
    """

    # Informative log to indicate the start of the knowledge base construction process
    print("Building Domain Knowledge Base for RAG retrieval...")
    
    # I initialize an empty list that will store all knowledge documents.
    # Each document corresponds to one mathematical concept (skill).
    knowledge_corpus = []
    
    # I iterate through every skill extracted from the ASSISTments dataset.
    # This ensures that my knowledge base is fully aligned with the training data.
    for skill_name, skill_id in skill_mapping_dict.items():
        
        # Here I synthetically generate pedagogical content for each skill.
        # In a production system, this step could be replaced with:
        # - LLM-generated explanations (e.g., OpenAI API)
        # - Educational knowledge graphs
        # - Expert-authored curriculum content
        #
        # However, for this project, I deliberately construct structured text
        # to simulate domain knowledge while maintaining simplicity and control.
        
        text_chunk = (
            f"Concept: {skill_name}. "
            f"Definition: This mathematical concept involves applying the rules of {skill_name} to solve problems. "
            f"Prerequisites: Mastery of basic arithmetic and prior algebra concepts related to {skill_name}. "
            f"Common Misconceptions: Students often fail to apply the correct order of operations or misunderstand the underlying principles of {skill_name}. "
            f"Intervention Strategy: Review step-by-step examples focusing on the core mechanics of {skill_name}."
        )
        
        # I construct a structured document for each skill.
        # This format is intentionally designed to support retrieval:
        # - skill_id: used for indexing and linking with the KT model
        # - skill_name: human-readable identifier
        # - pedagogical_text: the actual knowledge used in retrieval
        document = {
            "skill_id": skill_id,
            "skill_name": skill_name,
            "pedagogical_text": text_chunk
        }
        
        # I append each generated document into the knowledge corpus.
        knowledge_corpus.append(document)
        
    # Before saving, I ensure that the target directory exists.
    # This avoids runtime errors when writing the JSON file.
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # I serialize the entire knowledge corpus into a JSON file.
    # This file will later be used by the retrieval module (e.g., BM25 or vector search).
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(knowledge_corpus, f, indent=4)
        
    # Logging for confirmation and debugging purposes
    print(f"Successfully generated knowledge base with {len(knowledge_corpus)} concepts.")
    print(f"Saved to: {output_path}")
    
    # I return the generated corpus so it can be reused directly in memory if needed
    return knowledge_corpus


# --- Example Execution ---
if __name__ == "__main__":
    
    # Here I simulate a subset of skills that would normally be extracted 
    # from my preprocessing pipeline (data_process.py).
    #
    # In the full system:
    # - This dictionary will be automatically generated from the dataset
    # - Each skill corresponds to a unique concept in the KT task
    sample_skills_from_assistments = {
        "Equation Solving Two or Fewer Steps": 0,
        "Fraction Of": 1,
        "Addition Whole Numbers": 2
    }
    
    # I call the knowledge base generation function.
    # The output will be saved in the processed data directory,
    # which is part of my project structure.
    generate_synthetic_knowledge_base(
        sample_skills_from_assistments, 
        "../data/processed/math_knowledge_base.json"
    )