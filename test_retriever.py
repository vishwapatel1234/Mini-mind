import os
import shutil
from src.embedder import SemanticEmbedder
from src.vector_db import ChromaDBStore
from src.retriever import DocumentRetriever
from src.prompt_assembler import PromptBuilder

def run_retriever_tests():
    test_db_dir = "data/test_chroma_db"
    if os.path.exists(test_db_dir):
        shutil.rmtree(test_db_dir)

    # 1. Setup the components we've built previously
    print("Initializing Core Systems (Embedder & Vector DB)...")
    embedder = SemanticEmbedder("all-MiniLM-L6-v2")
    db_store = ChromaDBStore(persist_directory=test_db_dir, collection_name="test_knowledge_base")
    
    # 2. Inject mock data into our test DB just in case it's empty
    texts = [
        "Machine Learning (ML) is a core subset of AI.",
        "Deep Learning uses artificial neural networks with multiple layers.",
        "Backpropagation is an algorithm used to train neural networks. It computes gradients using the chain rule.",
        "A regular expression (shortened as regex) is a sequence of characters that specifies a search pattern."
    ]
    # We generate the real embeddings this time so the similarity search actually works mathematically
    print("Generating embeddings for mock DB...")
    embeddings = embedder.generate_embeddings(texts)
    db_store.add_chunks(texts, embeddings)
    
    # 3. Test the Retrieval Pipeline (Phase 6)
    retriever = DocumentRetriever(embedder, db_store)
    
    # Simulate User Question
    question = "How are neural networks trained computationally?"
    print(f"\n--- USER QUESTION ---\n{question}\n")
    
    print("Executing Vector Semantic Search for Top 2 Chunks...")
    # Step 6.1, 6.2, 6.3 automatically execute here
    docs, metadatas = retriever.retrieve(question, top_k=2)
    
    print("\n[Retrieved Chunks]")
    for i, doc in enumerate(docs, 1):
        print(f"Result {i}: {doc}")
        
    if "Backpropagation" not in docs[0]:
         print("\n[Failed] Retriever did not pull the semantically correct chunks.")
         return
         
    # 4. Test the Prompt Builder
    print("\n--- BUILDING LLM PROMPT ---")
    final_prompt = PromptBuilder.build_prompt(
        user_question=question,
        retrieved_chunks=docs
    )
    
    print(final_prompt)
    
    if "[Chunk 1]" in final_prompt and "Backpropagation" in final_prompt and "You are MiniMind" in final_prompt:
        print("\n[Passed] Prompt Builder successfully mapped the top-k results into the strict Gemini Context Mold!")
    else:
        print("\n[Failed] Prompt format constraint violation.")

if __name__ == "__main__":
    run_retriever_tests()
