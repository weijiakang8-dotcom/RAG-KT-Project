import json
import os
import warnings
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Suppress Hugging Face and SymPy FutureWarnings
warnings.filterwarnings('ignore', category=FutureWarning)

DEFAULT_KB_PATH = (
    Path(__file__).resolve().parent / "resources" / "math_knowledge_base.json"
)

class Knowledge_Retriever:
    """
    Dynamic Knowledge Retrieval Module for the RAG-KT framework.
    
    Implements a hybrid retrieval pipeline:
    1. Lexical Search: BM25 matching over a pedagogical JSON knowledge base.
    2. Semantic Encoding: Sentence-Transformer projection into continuous vector space.
    """
    
    def __init__(self, kb_path: str | os.PathLike | None = None):
        """
        Initializes the retriever and loads the domain knowledge graph.
        
        Args:
            kb_path (str): Path to the compiled math_knowledge_base.json file.
        """
        kb_path = kb_path or os.environ.get("RAG_KT_KB_PATH") or DEFAULT_KB_PATH
        if not os.path.exists(kb_path):
            raise FileNotFoundError(f"Knowledge base file not found at: {kb_path}. "
                                    f"Please execute build_knowledge_base.py first.")

        # Load pedagogical textual corpus
        with open(kb_path, encoding='utf-8') as f:
            self.kb_data = json.load(f)
        
        # O(1) Lookup table for rapid batch fetching during training epochs
        self.id_to_text = {doc['skill_id']: doc['pedagogical_text'] for doc in self.kb_data}
        
        # Prepare and tokenize lexical corpus for BM25
        self.corpus = [doc['pedagogical_text'] for doc in self.kb_data]
        tokenized_corpus = [doc.split(" ") for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        # Initialize semantic encoder ('all-MiniLM-L6-v2' -> 384 dimensions)
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')

    def get_batch_vectors(self, skill_ids_batch: np.ndarray) -> np.ndarray:
        """
        Fetches and encodes knowledge vectors across a complete sequence batch.
        
        Args:
            skill_ids_batch (np.ndarray): Tensor containing skill IDs [batch_size, seq_len].
            
        Returns:
            np.ndarray: Matrix of dense embeddings [batch_size, seq_len, 384].
        """
        batch_size, seq_len = skill_ids_batch.shape
        batch_vectors = np.zeros((batch_size, seq_len, 384))

        for i in range(batch_size):
            for j in range(seq_len):
                skill_id = int(skill_ids_batch[i, j])
                
                # Fetch text; employ default fallback constraint if out-of-vocabulary
                text = self.id_to_text.get(
                    skill_id, 
                    "General mathematical principle: Apply logical reasoning and fundamental axioms."
                )
                
                batch_vectors[i, j] = self.encoder.encode(text)
                
        return batch_vectors

    def retrieve_and_encode_single(self, query: str, top_k: int = 1) -> np.ndarray:
        """
        Individual query interface for downstream diagnostic visualizations.
        """
        tokenized_query = query.split(" ")
        top_docs = self.bm25.get_top_n(tokenized_query, self.corpus, n=top_k)
        retrieved_text = " ".join(top_docs)
        
        return self.encoder.encode(retrieved_text)
  
