import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer

class SemanticEmbedder:
    """
    Handles converting text chunks into dense semantic vector embeddings.
    Uses HuggingFace's sentence-transformers to execute tokenization,
    context-aware transformer encoding, and Mean Pooling.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initializes the embedding model.
        "all-MiniLM-L6-v2" is a 384-dimensional model optimized for 
        fast semantic search using Mean Pooling.
        """
        # Step 1: Initialize Transformer
        # This downloads (if not cached) and loads the neural network
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts: Union[str, List[str]]) -> List[List[float]]:
        """
        Takes raw text strings (chunks), and converts them into vectors.
        Internal pipeline: Tokinization -> Transformer Contextual Encoding -> Mean Pooling.
        """
        if isinstance(texts, str):
            texts = [texts]
            
        # Step 2, 3, 4, 5: Tokenization, Deep Lookup, Attention Mixing, and Mean Pooling
        # The `encode` method on SentenceTransformer natively handles the entire 
        # embedding pipeline and returns dense numpy arrays.
        # normalize_embeddings=True applies L2 normalization to the vectors so that
        # dot product search equals Cosine Similarity search.
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        
        # Convert to native python float lists for easy json serialization downstream
        if isinstance(embeddings, np.ndarray):
            return embeddings.tolist()
        return [embeddings.tolist()]
        
    def get_dimension(self) -> int:
        """Returns the vector dimensionality of the loaded model."""
        return self.model.get_sentence_embedding_dimension()
