import numpy as np
from src.embedder import SemanticEmbedder

def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """Computes cosine similarity between two L2 normalized vectors."""
    # Since vectors are already L2 normalized by the embedder, 
    # cosine similarity is just the dot product.
    return float(np.dot(v1, v2))

def run_embedding_tests():
    print("Initializing Embedding Model (this may take a moment to load weights)...")
    embedder = SemanticEmbedder("all-MiniLM-L6-v2")
    
    dim = embedder.get_dimension()
    print(f"Model loaded. Vector Dimensionality: {dim}")
    print("-" * 50)
    
    # Test Sentences
    s1 = "The cat sat comfortably on the mat."
    s2 = "A feline rested peacefully on the rug."
    s3 = "Quantum computing relies on superposition and entanglement."
    
    print("Generating vectors for test sentences...")
    # Step 1, 2, 3, 4, 5 executed here
    vectors = embedder.generate_embeddings([s1, s2, s3])
    
    v1, v2, v3 = vectors[0], vectors[1], vectors[2]
    
    print(f"\nVector shape check: Chunk 1 produced {len(v1)} floats.")
    print(f"Sample data (first 5 dims): {v1[:5]}")
    
    print("\n--- Semantic Similarity Search Verification ---")
    
    # Compare s1 with s2 (High semantic match)
    sim_match = cosine_similarity(v1, v2)
    print(f"Similarity ('{s1}' vs '{s2}'): {sim_match:.4f} (Expected: HIGH)")
    
    # Compare s1 with s3 (No semantic match)
    sim_diff = cosine_similarity(v1, v3)
    print(f"Similarity ('{s1}' vs '{s3}'): {sim_diff:.4f} (Expected: LOW)")
    
    if sim_match > sim_diff + 0.3:
        print("\n[Passed] Contextual Mean Pooling successfully grouped semantic meanings!")
    else:
        print("\n[Failed] Mean Pooling failed to differentiate contextual meanings.")

if __name__ == "__main__":
    run_embedding_tests()
