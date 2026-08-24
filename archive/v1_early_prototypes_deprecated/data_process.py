import pandas as pd


def process_assistments_dataset(csv_path):
    """
    In this function, I design a complete preprocessing pipeline specifically 
    tailored for the ASSISTments 2009 'skill_builder' dataset, which is widely 
    recognized as a benchmark dataset in Knowledge Tracing research.

    My objective is to transform raw tabular student interaction data into 
    sequential learning trajectories that can be directly consumed by a 
    sequence model (e.g., LSTM-based Knowledge Tracing).

    This preprocessing step is critical because:
    - Knowledge Tracing models require temporal sequences rather than flat data
    - The dataset contains missing and categorical values that must be cleaned
    - Skills must be converted into numerical representations for embedding layers

    Args:
        csv_path (str): 
            The file path to the ASSISTments 2009 skill_builder_data.csv dataset.

    Returns:
        sequences (list): 
            A list where each element corresponds to a student sequence:
            (skill_sequence, correct_sequence)

        skill_mapping (dict): 
            A dictionary mapping skill names (strings) to unique integer IDs.
            This mapping will later be used for embedding and RAG alignment.
    """

    # Logging to indicate dataset loading
    print(f"Loading ASSISTments 2009 dataset from {csv_path}...")
    
    # 1. Load dataset with encoding handling
    # I explicitly specify 'ISO-8859-1' encoding because ASSISTments data 
    # may contain special characters that are not compatible with default UTF-8.
    df = pd.read_csv(csv_path, encoding='ISO-8859-1')
    
    # 2. Data cleaning
    # I remove rows where 'skill_name' or 'correct' is missing.
    # These fields are essential:
    # - 'skill_name' defines the concept being practiced
    # - 'correct' is the supervision signal (label)
    df = df.dropna(subset=['skill_name', 'correct'])
    
    # 3. Skill encoding (categorical → numerical)
    # I extract all unique skill names from the dataset.
    unique_skills = df['skill_name'].unique()
    
    # I assign each skill a unique integer ID.
    # This is required because neural networks cannot process string inputs directly.
    skill_mapping = {skill: i for i, skill in enumerate(unique_skills)}
    
    # I map the original skill_name column into a new numerical column 'skill_id'.
    df['skill_id'] = df['skill_name'].map(skill_mapping)
    
    # I ensure that the 'correct' column is explicitly stored as integer (0 or 1).
    # This is important for loss computation (e.g., Binary Cross Entropy).
    df['correct'] = df['correct'].astype(int)
    
    # 4. Sequence construction (core transformation)
    # Knowledge Tracing models require ordered sequences of interactions.
    #
    # I sort the dataset by:
    # - 'user_id' to group by student
    # - 'order_id' to preserve temporal interaction order
    df = df.sort_values(by=['user_id', 'order_id'])
    
    # I initialize an empty list to store all student sequences
    sequences = []
    
    # I group the dataset by 'user_id', so each group corresponds to one student
    user_groups = df.groupby('user_id')
    
    # I iterate through each student’s interaction history
    for user_id, group in user_groups:
        
        # Extract the sequence of skill IDs for this student
        skill_seq = group['skill_id'].tolist()
        
        # Extract the corresponding correctness labels
        correct_seq = group['correct'].tolist()
        
        # I apply a filtering condition:
        # Only keep sequences with at least 3 interactions.
        #
        # Reason:
        # - Very short sequences do not provide meaningful temporal patterns
        # - This improves training stability and model learning quality
        if len(skill_seq) > 2:
            sequences.append((skill_seq, correct_seq))
            
    # Logging for transparency and debugging
    print(f"Processed {len(sequences)} valid student sequences.")
    print(f"Total unique math skills identified: {len(skill_mapping)}")
    
    # Return:
    # - sequences: ready for model input
    # - skill_mapping: required for embedding and RAG knowledge linking
    return sequences, skill_mapping


# --- Example Usage (Integration with the cloned repo) ---
# if __name__ == "__main__":
#     seqs, skills = process_assistments_dataset("../data/raw/skill_builder_data.csv")
#     # These 'seqs' will now be fed into the Dataloader from 'knowledge-tracing-collection-pytorch'