import os
import time
import logging
import streamlit as st

# Suppress debug logs for clean execution
os.environ["ANONYMIZED_TELEMETRY"] = "False"
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger().setLevel(logging.CRITICAL) 

from src.embedder import SemanticEmbedder
from src.vector_db import ChromaDBStore
from src.retriever import DocumentRetriever
from src.llm_generator import LLMGenerator
from src.agent import MiniAgent
from src.router import QueryRouter
from src.query_rewriter import QueryRewriter
from src.notes_generator import NotesGenerator

# ==============================================================================
# UI Configuration
# ==============================================================================
st.set_page_config(
    page_title="MiniMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# Premium CSS Design System
# ==============================================================================
st.markdown("""
<style>
    /* ── Import Google Font ───────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ── Global Overrides ────────────────────────────────────────── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    /* ── Main Container ──────────────────────────────────────────── */
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 960px;
    }

    /* ── Sidebar Styling ─────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 40%, #16213e 100%) !important;
        border-right: 1px solid rgba(99, 102, 241, 0.15);
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #c7d2fe !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }

    /* ── Chat Messages ───────────────────────────────────────────── */
    .stChatMessage {
        border-radius: 16px !important;
        padding: 16px 20px !important;
        margin-bottom: 12px !important;
        backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.08) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stChatMessage:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.08);
    }

    /* ── Chat Input ──────────────────────────────────────────────── */
    .stChatInputContainer {
        padding-bottom: 1.5rem;
    }
    .stChatInputContainer textarea {
        border-radius: 14px !important;
        border: 1.5px solid rgba(99, 102, 241, 0.3) !important;
        padding: 14px 18px !important;
        font-size: 0.95rem !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .stChatInputContainer textarea:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15) !important;
    }

    /* ── Buttons ──────────────────────────────────────────────────── */
    .stButton > button {
        border-radius: 12px !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em;
        padding: 0.6rem 1.2rem !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        border: none !important;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
        color: white !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45) !important;
    }
    .stButton > button[kind="secondary"],
    .stDownloadButton > button {
        background: rgba(99, 102, 241, 0.08) !important;
        color: #818cf8 !important;
        border: 1.5px solid rgba(99, 102, 241, 0.25) !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    .stDownloadButton > button:hover {
        background: rgba(99, 102, 241, 0.15) !important;
        border-color: #6366f1 !important;
        transform: translateY(-1px);
    }

    /* ── Alert Boxes ─────────────────────────────────────────────── */
    .stAlert {
        border-radius: 12px !important;
        border: none !important;
    }

    /* ── Expander ────────────────────────────────────────────────── */
    .streamlit-expanderHeader {
        border-radius: 12px !important;
        font-weight: 600 !important;
    }

    /* ── Dividers ────────────────────────────────────────────────── */
    section[data-testid="stSidebar"] hr {
        border-color: rgba(99, 102, 241, 0.15) !important;
        margin: 1rem 0 !important;
    }

    /* ── Custom Badge Classes ────────────────────────────────────── */
    .route-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-bottom: 12px;
    }
    .badge-rag {
        background: rgba(16, 185, 129, 0.12);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.25);
    }
    .badge-agent {
        background: rgba(251, 146, 60, 0.12);
        color: #fb923c;
        border: 1px solid rgba(251, 146, 60, 0.25);
    }
    .badge-error {
        background: rgba(239, 68, 68, 0.12);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.25);
    }

    /* ── Sidebar Status Cards ────────────────────────────────────── */
    .status-card {
        background: rgba(99, 102, 241, 0.06);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .status-card-title {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8 !important;
        margin-bottom: 4px;
        font-weight: 600;
    }
    .status-card-value {
        font-size: 1.15rem;
        font-weight: 700;
        color: #c7d2fe !important;
    }
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #34d399;
        margin-right: 6px;
        box-shadow: 0 0 8px rgba(52, 211, 153, 0.5);
        animation: pulse-dot 2s infinite;
    }
    @keyframes pulse-dot {
        0%, 100% { opacity: 1; box-shadow: 0 0 8px rgba(52, 211, 153, 0.5); }
        50% { opacity: 0.6; box-shadow: 0 0 14px rgba(52, 211, 153, 0.8); }
    }

    /* ── Tool Pills ──────────────────────────────────────────────── */
    .tool-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: rgba(99, 102, 241, 0.08);
        border: 1px solid rgba(99, 102, 241, 0.18);
        border-radius: 8px;
        padding: 6px 12px;
        margin: 3px 2px;
        font-size: 0.78rem;
        font-weight: 500;
        color: #a5b4fc !important;
        transition: all 0.15s ease;
    }
    .tool-pill:hover {
        background: rgba(99, 102, 241, 0.15);
        transform: translateY(-1px);
    }

    /* ── Hero Header ─────────────────────────────────────────────── */
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1 0%, #a78bfa 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -0.03em;
        line-height: 1.2;
        margin-bottom: 2px;
    }
    .hero-subtitle {
        font-size: 0.92rem;
        color: #94a3b8;
        font-weight: 400;
        line-height: 1.6;
        margin-bottom: 1.5rem;
    }

    /* ── Sidebar Logo Area ───────────────────────────────────────── */
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 8px 0 16px 0;
    }
    .sidebar-brand-icon {
        font-size: 1.8rem;
    }
    .sidebar-brand-text {
        font-size: 1.2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .sidebar-brand-version {
        font-size: 0.65rem;
        color: #64748b !important;
        font-weight: 500;
        letter-spacing: 0.05em;
    }

    /* ── Timer Badge ─────────────────────────────────────────────── */
    .timer-badge {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        font-size: 0.72rem;
        color: #64748b;
        font-weight: 500;
        margin-top: 8px;
        opacity: 0.7;
    }

    /* ── Section Headers in Sidebar ───────────────────────────────── */
    .sidebar-section {
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #64748b !important;
        font-weight: 700;
        margin: 16px 0 8px 0;
        padding-bottom: 4px;
        border-bottom: 1px solid rgba(99, 102, 241, 0.1);
    }

    /* ── Notes Preview Box ───────────────────────────────────────── */
    .notes-preview {
        background: rgba(99, 102, 241, 0.04);
        border: 1px solid rgba(99, 102, 241, 0.12);
        border-radius: 12px;
        padding: 14px;
        max-height: 300px;
        overflow-y: auto;
        font-size: 0.82rem;
        line-height: 1.6;
        color: #cbd5e1 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# Model & Backend Initialization (Cached!)
# ==============================================================================
# Get API keys from environment variable (comma-separated or single)
env_keys = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY")
API_KEYS = [k.strip() for k in env_keys.split(",")] if env_keys else []

@st.cache_resource(show_spinner="Initializing AI Pipelines... Please wait.")
def load_ai_backend():
    """
    Loads the heavy AI components EXACTLY ONCE when the server boots.
    This prevents memory leaks and ensures instant web responses.
    """
    try:
        # 1. Base Engines
        embedder = SemanticEmbedder("all-MiniLM-L6-v2")
        db_store = ChromaDBStore(persist_directory="data/chroma_db", collection_name="minimind_base")
        
        # 2. RAG Pathway
        retriever = DocumentRetriever(embedder, db_store)
        llm = LLMGenerator(api_keys=API_KEYS)
        
        # 3. Agent Pathway
        agent = MiniAgent(api_keys=API_KEYS)
        
        # 4. Routing & Rewriting Phase 11
        rewriter = QueryRewriter(api_keys=API_KEYS)
        router = QueryRouter(retriever, llm, agent, rewriter=rewriter, confidence_threshold=0.7)
        
        # 5. Study Notes Generator Phase 12 (Parallel Mode)
        notes_gen = NotesGenerator(api_keys=API_KEYS, db_store=db_store, max_chunks=20)
        
        return router, notes_gen, db_store.collection.count()
    except Exception as e:
        st.error(f"Fatal Error Initializing Backend: {e}")
        st.stop()

# Boot sequence
router, notes_gen, document_count = load_ai_backend()

# ==============================================================================
# Visual Interface: Sidebar
# ==============================================================================
with st.sidebar:
    # Brand Header
    st.markdown("""
    <div class="sidebar-brand">
        <span class="sidebar-brand-icon">🧠</span>
        <div>
            <div class="sidebar-brand-text">MiniMind AI</div>
            <div class="sidebar-brand-version">v2.0 — Hybrid Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Status Cards
    st.markdown('<div class="sidebar-section">System Status</div>', unsafe_allow_html=True)
    
    st.markdown(f"""
    <div class="status-card">
        <div class="status-card-title">Engine Status</div>
        <div class="status-card-value"><span class="status-dot"></span>All Systems Online</div>
    </div>
    <div class="status-card">
        <div class="status-card-title">Vector Database</div>
        <div class="status-card-value">📚 {document_count} chunks indexed</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Active Tools
    st.markdown('<div class="sidebar-section">Active Tools</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style="display: flex; flex-wrap: wrap; gap: 4px;">
        <span class="tool-pill">📄 Document RAG</span>
        <span class="tool-pill">🧮 Calculator</span>
        <span class="tool-pill">📅 Calendar</span>
        <span class="tool-pill">🌐 Wikipedia</span>
        <span class="tool-pill">✨ Query Rewriter</span>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Feature 12: Parallel Study Notes Workflow
    st.markdown('<div class="sidebar-section">Document Mastery</div>', unsafe_allow_html=True)
    st.caption("Compress all indexed pages into structured study notes.")
    
    if st.button("✨ Generate Study Notes", use_container_width=True, type="primary"):
        with st.spinner("Analyzing Database and Assembling Notes..."):
            if notes_gen:
                generated_markdown = notes_gen.generate_notes()
                
                # Render it in an expandable box inside the sidebar (or display later)
                st.session_state["study_notes"] = generated_markdown
            else:
                st.error("Notes Generator Offline.")

    # Render Download Button if generated
    if "study_notes" in st.session_state:
        st.download_button(
            label="📥 Download as Text File (.txt)",
            data=st.session_state["study_notes"],
            file_name="study_notes.txt",
            mime="text/plain",
            use_container_width=True
        )
        
        with st.expander("📋 Preview Notes", expanded=False):
            st.markdown(st.session_state["study_notes"])
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 8px 0;">
        <span style="font-size: 0.68rem; color: #475569; font-weight: 500;">
            Powered by Google Gemini 2.5 Flash & ChromaDB
        </span>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# Visual Interface: Main Chat Layout
# ==============================================================================
st.markdown("""
<div class="hero-title">🧠 MiniMind Hybrid AI</div>
<div class="hero-subtitle">
    Ask questions about your <strong>uploaded documents</strong>, run <strong>math calculations</strong>, 
    check the <strong>system clock</strong>, or search <strong>Wikipedia</strong> — all powered by intelligent routing.
</div>
""", unsafe_allow_html=True)

# Initialize chat history in Streamlit session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing chat history iteratively
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"], unsafe_allow_html=True)

# ==============================================================================
# Chat Execution Loop
# ==============================================================================
if prompt := st.chat_input("Ask MiniMind anything..."):
    # 1. Store and display User Input instantly
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Trigger the AI Backend Generation
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        with st.spinner("Analyzing request & querying vector space..."):
            start_time = time.time()
            
            try:
                # The single entrypoint for the entire Phase 1->8 architecture
                # Now passing chat history for Phase 11 Semantic Coreference Resolution
                full_response = router.route_query(prompt, chat_history=st.session_state.messages[:-1])
            except Exception as e:
                full_response = f"**System Runtime Error:** {str(e)}"
                
            elapsed = time.time() - start_time
            
            # Extract Routing Metadata securely
            route_taken = getattr(router, 'last_route', 'Unknown')
            tool_used = getattr(router.agent, 'last_used_tool', None)
            
            # Build visual context badge (HTML version)
            if full_response.startswith("**System"):
                badge_html = '<div class="route-badge badge-error">🔴 System Error</div>'
            elif route_taken == "RAG":
                badge_html = '<div class="route-badge badge-rag">🟢 Routed via Local Document RAG</div>'
            elif route_taken == "Agent" and tool_used:
                badge_html = f'<div class="route-badge badge-agent">🟠 Agent Tool: {tool_used}</div>'
            else:
                badge_html = '<div class="route-badge badge-agent">🟠 Agent Reasoning</div>'
            
            timer_html = f'<div class="timer-badge">⏱️ Generated in {elapsed:.2f}s</div>'
            
            # Format the answer
            final_formatted_response = f"{badge_html}\n\n{full_response}\n\n{timer_html}"
            
        # Display the result
        message_placeholder.markdown(final_formatted_response, unsafe_allow_html=True)
    
    # 3. Store the AI's response in history
    st.session_state.messages.append({"role": "assistant", "content": final_formatted_response})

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

