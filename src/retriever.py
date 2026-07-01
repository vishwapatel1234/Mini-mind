from src.embedder import SemanticEmbedder
from src.vector_db import ChromaDBStore
from typing import List, Dict, Any, Tuple

class DocumentRetriever:
    """
    Acts as the bridge between user queries and the vector database.
    Responsible for executing Steps 6.1 (Receive Query), 6.2 (Embed Query), 
    and 6.3 (Similarity Search).
    """
    def __init__(self, embedder: SemanticEmbedder, db_store: ChromaDBStore):
        self.embedder = embedder
        self.db_store = db_store
        
    def retrieve(self, user_question: str, top_k: int = 4) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        Takes a user question, converts it to a vector, and retrieves the most similar chunks.
        Returns a tuple of (List of Chunk Texts, List of Corresponding Metadata).
        """
        # Step 6.2: Query embedding
        # Generate the L2 normalized vector for the question
        query_vector = self.embedder.generate_embeddings(user_question)[0]
        
        # Step 6.3: Similarity search (Nearest Neighbor)
        documents, metadatas, distances = self.db_store.search(
            query_embedding=query_vector,
            n_results=top_k
        )
        
        return documents, metadatas
