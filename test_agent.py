import os
from src.embedder import SemanticEmbedder
from src.vector_db import ChromaDBStore
from src.retriever import DocumentRetriever
from src.llm_generator import LLMGenerator
from src.agent import MiniAgent
from src.router import QueryRouter
from src.query_rewriter import QueryRewriter

# Replace with User's keys from environment variables
env_keys = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY")
API_KEYS = [k.strip() for k in env_keys.split(",")] if env_keys else []


def run_agent_tests():
    print("Initializing Core RAG & Agent Systems...")
    try:
        # Load all 7 phases to create full pipeline
        embedder = SemanticEmbedder("all-MiniLM-L6-v2")
        db_store = ChromaDBStore(persist_directory="data/test_chroma_db", collection_name="test_knowledge_base")
        retriever = DocumentRetriever(embedder, db_store)
        llm = LLMGenerator(api_keys=API_KEYS)
        
        # Phase 8 (Dynamism)
        agent = MiniAgent(api_keys=API_KEYS)
        rewriter = QueryRewriter(api_keys=API_KEYS)
        router = QueryRouter(retriever, llm, agent, rewriter=rewriter, confidence_threshold=0.7)
    except Exception as e:
        print(f"Failed to initialize systems: {e}")
        return
        
    print("\n" + "="*50)
    print("TEST A: Pure Math Query (Agent Action Expected)")
    print("="*50)
    q1 = "What is 234 * 567?"
    print(f"User Asked: {q1}\n")
    # This should fail RAG confidence (no math in local docs) and route to Agent -> Calculator
    ans1 = router.route_query(q1)
    print(f"\n[Final Response]:\n{ans1}")
    
    print("\n" + "="*50)
    print("TEST B: Document Search (RAG Pipeline Expected)")
    print("="*50)
    q2 = "How are neural networks trained computationally?"
    print(f"User Asked: {q2}\n")
    # This should pass RAG confidence and route to Gemini Directly hitting "Backpropagation"
    ans2 = router.route_query(q2)
    print(f"\n[Final Response]:\n{ans2}")
    
    print("\n" + "="*50)
    print("TEST C: General Knowledge (Agent Action Expected)")
    print("="*50)
    q3 = "Who is the CEO of Microsoft?"
    print(f"User Asked: {q3}\n")
    # This should fail RAG confidence, route to Agent -> Wikipedia
    ans3 = router.route_query(q3)
    print(f"\n[Final Response]:\n{ans3}")

if __name__ == "__main__":
    run_agent_tests()
