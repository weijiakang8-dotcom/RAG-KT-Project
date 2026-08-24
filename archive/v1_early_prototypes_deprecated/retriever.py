import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class Knowledge_Retriever:
    """
    Dynamic Retrieval Module for the RAG-KT framework.
    
    Utilizes the BM25 lexical ranking function to retrieve relevant explicit 
    pedagogical concepts from a predefined mathematical knowledge graph.
    The retrieved text is subsequently encoded into dense vectors to facilitate 
    neural fusion within the DKT architecture.
    """
    def __init__(self, knowledge_corpus: list):
        """
        Initializes the retrieval corpus and the pre-trained embedding model.
        
        Args:
            knowledge_corpus (list): A collection of pedagogical text chunks containing 
                                     definitions, prerequisites, and common misconceptions.
        """
        self.corpus = knowledge_corpus
        
        # Tokenize the corpus for BM25 indexing
        tokenized_corpus = [doc.split(" ") for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        # Initialize a lightweight pre-trained language model for dense vector encoding.
        # 'all-MiniLM-L6-v2' is selected for its optimal balance between semantic capture 
        # and computational efficiency in educational deployments.
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')

    def retrieve_and_encode(self, query: str, top_k: int = 1) -> np.ndarray:
        """
        Executes the retrieval pipeline for a given student error context.
        
        Args:
            query (str): The target mathematical skill/concept to query.
            top_k (int): Number of top relevant documents to retrieve.
            
        Returns:
            np.ndarray: A dense continuous vector representation of the retrieved text.
        """
        tokenized_query = query.split(" ")
        
        # Retrieve the most pedagogically relevant text chunk
        top_docs = self.bm25.get_top_n(tokenized_query, self.corpus, n=top_k)
        retrieved_text = " ".join(top_docs)
        
        # Project the retrieved text into a dense semantic space for neural fusion
        dense_vector = self.encoder.encode(retrieved_text)
        
        return dense_vector
  