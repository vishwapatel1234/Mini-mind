import os
import sys
import time
import logging
from typing import List

# Disable ChromaDB telemetry and adjust logging to keep the console beautiful
os.environ["ANONYMIZED_TELEMETRY"] = "False"
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)

from src.document_parser import DocumentParser
from src.text_normalizer import TextCleaner
from src.chunker import TextChunker
from src.embedder import SemanticEmbedder
from src.vector_db import ChromaDBStore
from src.retriever import DocumentRetriever
from src.llm_generator import LLMGenerator
from src.agent import MiniAgent
from src.router import QueryRouter
from src.query_rewriter import QueryRewriter

# ==============================================================================
# ANSI Color Codes for Beautiful CLI Design
# ==============================================================================
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    RED = '\033[91m'
    RESET = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# ==============================================================================
# Initialization & Ingestion Pipeline
# ==============================================================================
def initialize_knowledge_base():
    """Reads docs from data/ folder, parses, cleans, chunks, and embeds them."""
    data_dir = "data"
    docs_to_process = []
    
    # Supported extensions
    valid_exts = [".txt", ".pdf", ".docx"]
    
    for filename in os.listdir(data_dir):
        if any(filename.endswith(ext) for ext in valid_exts) and not filename.startswith("~"):
            docs_to_process.append(os.path.join(data_dir, filename))
            
    if not docs_to_process:
        print(f"{Colors.WARNING}No documents found in '{data_dir}/'. MiniMind will rely solely on its Agent tools.{Colors.RESET}")
        return []

    print(f"{Colors.CYAN}\n[1/3] Parsing documents...{Colors.RESET}")
    all_chunks = []
    cleaner = TextCleaner()
    # 512 tokens with 50 token overlap
    chunker = TextChunker(chunk_size_tokens=512, overlap_tokens=50) 
    
    for filepath in docs_to_process:
        print(f"  -> Extracting: {os.path.basename(filepath)}")
        try:
            # Phase 1: Parse
            raw_text = DocumentParser.parse(filepath)
            
            # Phase 2: Clean
            cleaned_text = cleaner.normalize(raw_text)
            
            # Phase 3: Chunk
            chunks = chunker.chunk_text(cleaned_text)
            print(f"     Generated {len(chunks)} chunks.")
            
            # Attach Metadata
            for i, chunk in enumerate(chunks):
                all_chunks.append({
                    "text": chunk,
                    "metadata": {"source": os.path.basename(filepath), "chunk_id": i}
                })
        except Exception as e:
            print(f"{Colors.RED}     Error processing {filepath}: {e}{Colors.RESET}")

    return all_chunks

def populate_database(db_store: ChromaDBStore, embedder: SemanticEmbedder, chunks: List[dict]):
    """Embeds textual chunks and saves them to ChromaDB."""
    if not chunks:
        return
        
    print(f"{Colors.CYAN}\n[2/3] Generating Semantic Embeddings (Vector Math)...{Colors.RESET}")
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    
    # Phase 4: Embed
    embeddings = embedder.generate_embeddings(texts)
    
    print(f"{Colors.CYAN}[3/3] Storing in Chroma Vector Database...{Colors.RESET}")
    # Phase 5: Database Store
    db_store.add_chunks(texts, embeddings, metadatas)
    print(f"{Colors.GREEN}Successfully indexed {len(texts)} semantic blocks!{Colors.RESET}")

# ==============================================================================
# Main Application Loop
# ==============================================================================
def main():
    os.system('cls' if os.name == 'nt' else 'clear')
    print(f"{Colors.HEADER}{Colors.BOLD}")
    print("===============================================================")
    print("   🧠 MINIMIND : HYBRID RAG + REACT AGENT AI SYSTEM")
    print("===============================================================")
    print(f"{Colors.RESET}")
    
    # Get API keys from environment variable (comma-separated or single)
    env_keys = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY")
    API_KEYS = [k.strip() for k in env_keys.split(",")] if env_keys else []
    
    print(f"{Colors.BLUE}Initializing MiniMind Core Subsystems...{Colors.RESET}")
    
    try:
        # 1. Base Engines
        embedder = SemanticEmbedder("all-MiniLM-L6-v2")
        db_store = ChromaDBStore(persist_directory="data/chroma_db", collection_name="minimind_base")
        
        # Check if DB is empty, if so, trigger ingestion
        if db_store.collection.count() == 0:
            print(f"{Colors.WARNING}Database is empty. Initiating knowledge ingestion sequence...{Colors.RESET}")
            extracted_chunks = initialize_knowledge_base()
            populate_database(db_store, embedder, extracted_chunks)
        else:
            print(f"{Colors.GREEN}✓ Document Database loaded ({db_store.collection.count()} chunks indexed).{Colors.RESET}")

        # 2. RAG Pathway
        retriever = DocumentRetriever(embedder, db_store)
        llm = LLMGenerator(api_keys=API_KEYS)
        
        # 3. Agent Pathway
        agent = MiniAgent(api_keys=API_KEYS)
        
        # 4. Neural Router (Set to 0.7 confidence as tuned) + Query Rewriter
        # Suppress logging in UI for cleaner user experience
        logging.getLogger().setLevel(logging.CRITICAL) 
        rewriter = QueryRewriter(api_keys=API_KEYS)
        router = QueryRouter(retriever, llm, agent, rewriter=rewriter, confidence_threshold=0.7)
        
        print(f"{Colors.GREEN}✓ AI Generator (Gemini 2.5 Flash w/ Fallback) initialized.{Colors.RESET}")
        print(f"{Colors.GREEN}✓ ReAct Agent & Python Tools (Math/Calendar/Wiki) online.{Colors.RESET}")
        
    except Exception as e:
        print(f"{Colors.RED}\nFATAL ERROR initializing systems: {e}{Colors.RESET}")
        sys.exit(1)

    print(f"\n{Colors.HEADER}==============================================================={Colors.RESET}")
    print(f"{Colors.BOLD}System Ready.{Colors.RESET} Type your questions below. (Type 'exit' or 'quit' to terminate)")
    print(f"{Colors.HEADER}==============================================================={Colors.RESET}\n")

    # The Interactive Terminal Loop
    while True:
        try:
            # Gather Input
            user_input = input(f"{Colors.CYAN}{Colors.BOLD}User > {Colors.RESET}")
            if user_input.lower() in ['exit', 'quit']:
                print(f"{Colors.BLUE}\nShutting down MiniMind. Goodbye!{Colors.RESET}")
                break
            if not user_input.strip():
                continue
                
            print(f"{Colors.WARNING}Thinking...{Colors.RESET}", end='\r')
            
            # Route and Generate Answer
            start_time = time.time()
            answer = router.route_query(user_input)
            elapsed = time.time() - start_time
            
            # Print Output
            print(' ' * 20, end='\r') # Clear the thinking line
            print(f"{Colors.GREEN}{Colors.BOLD}MiniMind > {Colors.RESET}{answer}")
            print(f"{Colors.BLUE}(Generated in {elapsed:.2f}s){Colors.RESET}\n")
            
        except KeyboardInterrupt:
            print(f"{Colors.BLUE}\nShutting down MiniMind. Goodbye!{Colors.RESET}")
            break
        except Exception as e:
            print(f"\n{Colors.RED}Runtime Error: {e}{Colors.RESET}\n")

if __name__ == "__main__":
    main()

# ==============================================================================
# MINIMIND SYSTEM DETAILS & ARCHITECTURE
# ==============================================================================
# MiniMind is a hybrid RAG (Retrieval-Augmented Generation) + ReAct Agent system.
# It intelligently routes user queries between local document context (RAG) and
# external/autonomous tools (Calculator, Calendar, Wikipedia) based on semantic confidence.
#
# ── CORE ARCHITECTURE & PIPELINE PHASES ───────────────────────────────────────
# 1. DOCUMENT INGESTION & PARSING (src/document_parser.py, src/pdf_parser.py, etc.)
#    - Supports parsing of PDF, DOCX, and TXT files from the 'data/' directory.
#
# 2. TEXT NORMALIZATION (src/text_normalizer.py)
#    - Standardizes case, cleans whitespaces, strips junk characters, and normalizes formatting.
#
# 3. SEMANTIC TOKEN-BASED CHUNKING (src/chunker.py)
#    - Implements a Semantic Sliding Window chunking algorithm based on tiktoken token counts.
#
# 4. SEMANTIC EMBEDDINGS (src/embedder.py)
#    - Generates vector representations of document chunks using sentence-transformers (all-MiniLM-L6-v2).
#
# 5. VECTOR STORAGE & RETRIEVAL (src/vector_db.py, src/retriever.py)
#    - Indexes embeddings in a ChromaDB collection and performs cosine similarity queries.
#
# 6. QUERY REWRITING (src/query_rewriter.py)
#    - Resolves conversational coreferences and mathematically optimizes search strings via LLM.
#
# 7. LLM ENGINE WITH KEY ROTATION (src/llm_generator.py)
#    - Interacts with Google Gemini (2.5 Flash / 1.5 Flash Fallback) using rotating API keys.
#
# 8. NEURAL ROUTING (src/router.py)
#    - Calculates confidence threshold over RAG search results to route requests to RAG or Agent.
#
# 9. REACT AGENT & TOOLS (src/agent.py, src/tools.py)
#    - Executes action steps (Thought -> Action -> Observation -> Thought -> Final Answer).
#    - Equipped with Calculator, Calendar (current time), and Wikipedia APIs.
#
# 10. STUDY NOTES GENERATION (src/notes_generator.py)
#     - Summarizes all indexed documents in parallel into structured markdown study notes.
#
# ── ENVIRONMENT CONFIGURATION ─────────────────────────────────────────────────
# The application reads Gemini API Keys from:
# - GEMINI_API_KEY: Single fallback key.
# - GEMINI_API_KEYS: A comma-separated list of keys for automatic rate limit rotation.
#
# ── HOW TO RUN MINIMIND ────────────────────────────────────────────────────────
# - Command Line Interface (CLI):
#   python main.py
# - Streamlit Web Dashboard:
#   streamlit run app.py
# ==============================================================================

