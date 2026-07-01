import os
import uuid
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Tuple

class ChromaDBStore:
    """
    Manages the Vector Database using Chroma DB.
    Handles storing the [Chunk Text, Metadata, Embeddings] inside
    an HNSW (Hierarchical Navigable Small World) index for fast Nearest Neighbor Search.
    """
    
    def __init__(self, persist_directory: str = "data/chroma_db", collection_name: str = "minimind_knowledge_base"):
        """
        Initializes the Chroma DB client.
        We use a PersistentClient so the database state saves locally.
        """
        # Ensure the directory exists
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize Persistent Local Chroma Client
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Step 1: Collection Creation
        # Get or create the semantic table for our knowledge base
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"} # Explicitly set similarity metric to Cosine Similarity
        )
        
    def add_chunks(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None):
        """
        Step 2: Adds document chunks and their embeddings into the collection.
        Step 3: Chroma natively updates the HNSW index under the hood.
        """
        if len(texts) != len(embeddings):
            raise ValueError("The number of texts and embeddings must match.")
            
        # We must generate a unique ID for every single chunk inserted
        ids = [str(uuid.uuid4()) for _ in texts]
        
        # Execute to Chroma
        if metadatas is None:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts
            )
        else:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )
        
    def search(self, query_embedding: List[float], n_results: int = 3) -> Tuple[List[str], List[Dict[str, Any]], List[float]]:
        """
        Accepts a mathematically generated query vector, and executes the HNSW
        nearest neighbor search. Returns the nearest Strings, Metadata, and corresponding Distances.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        # Chroma returns lists of lists since it expects batch querying. Extract the first row.
        documents = results['documents'][0] if results['documents'] else []
        metadatas = results['metadatas'][0] if results['metadatas'] else []
        distances = results['distances'][0] if results['distances'] else []
        
        return documents, metadatas, distances

    def count(self) -> int:
        """Returns the total number of vectors securely stored in the HNSW index."""
        return self.collection.count()
