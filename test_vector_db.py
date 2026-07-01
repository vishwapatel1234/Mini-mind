import shutil
import os
from src.vector_db import ChromaDBStore

def run_db_tests():
    test_db_dir = "data/test_chroma_db"
    
    # Clean up test environment if it exists from a previous run
    if os.path.exists(test_db_dir):
        shutil.rmtree(test_db_dir)
        
    print("--- Testing ChromaDB Workflow ---")
    
    # Step 1: Initialize DB
    print("1. Initializing Persistent Chroma DB Client & Collection...")
    db = ChromaDBStore(persist_directory=test_db_dir, collection_name="test_knowledge_base")
    
    # Fake Embeddings & Metadata
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "A fast auburn canine leaps across a resting hound.",
        "Deep Learning models rely on neural networks to extract features."
    ]
    # Fake 5-dimensional vectors (just for storage engine testing, not math testing)
    vectors = [
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.2, 0.3, 0.4, 0.5, 0.6],  # Simulating similarity to Chunk 1
        [-0.9, -0.8, -0.7, -0.6, -0.5] # Completely different
    ]
    metadatas = [
        {"source": "fox_story.txt", "page": 1},
        {"source": "fox_story.txt", "page": 2},
        {"source": "ai_book.pdf", "page": 42}
    ]
    
    # Step 2 & 3: Add to HNSW Index
    print("2. Storing Chunks, UUIDs, MetaData, and Vectors into HNSW Index...")
    db.add_chunks(texts, vectors, metadatas)
    
    count = db.count()
    print(f"Total Vectors in storage: {count} (Expected: 3)")
    
    # Step 4: Search Verification
    print("3. Executing Nearest Neighbor Query against the HNSW DB...")
    # Passing a query vector almost identical to vector 1
    query_vec = [0.15, 0.25, 0.35, 0.45, 0.55] 
    
    # Fetch top 2
    res_docs, res_meta, res_dist = db.search(query_vec, n_results=2)
    
    print("\n--- RESULTS FETCHED NATIVELY FROM DB ---")
    for i in range(len(res_docs)):
        print(f"Match [{i+1}] (Distance: {res_dist[i]:.4f}) -> {res_meta[i]['source']} (Page {res_meta[i]['page']})")
        print(f"Text String: {res_docs[i]}\n")
        
    if "fox" in res_docs[0] or "canine" in res_docs[0]:
        print("\n[Passed] ChromaDB successfully constructed the HNSW index and natively returned String/Metadata blocks alongside mathematical Neighbors!")
    else:
        print("\n[Failed] Database retrieval mismatch.")

if __name__ == "__main__":
    run_db_tests()
