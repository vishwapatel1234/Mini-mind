# MiniMind — Hybrid RAG + ReAct Agent AI System

MiniMind is an intelligent assistant that blends Retrieval-Augmented Generation (RAG) over locally parsed documents with a ReAct (Reasoning and Action) Agent capable of executing tools autonomously. It dynamically routes queries based on a confidence threshold.

---

### 📂 Directory & File Structure

* **`main.py`**: The CLI-based interactive chat interface loop.
* **`app.py`**: The premium web dashboard UI powered by Streamlit.
* **`src/`** (Core Engine Modules):
  * **`agent.py`**: Implementation of the ReAct Agent logic (Thought ➔ Action ➔ Observation ➔ Final Answer).
  * **`tools.py`**: Python tools executed by the Agent (Calculator, Current Time Calendar, Wikipedia search).
  * **`router.py`**: The Neural Router that evaluates query relevance and sends queries to RAG or the Agent.
  * **`llm_generator.py`**: Integrates Gemini 2.5 Flash and Gemini 1.5 Flash (fallback) with key-rotation logic.
  * **`notes_generator.py`**: Generates comprehensive structured study guides from all database chunks in parallel.
  * **`query_rewriter.py`**: Resolves conversational coreferences and mathematically refines search strings.
  * **`embedder.py`**: Generates text embeddings using `sentence-transformers` (`all-MiniLM-L6-v2`).
  * **`vector_db.py`**: Interacts with the Chroma vector database to store and fetch chunks.
  * **`chunker.py`**: Semantic sliding window token-based text chunker using `tiktoken`.
  * **`document_parser.py`**, **`pdf_parser.py`**, **`docx_parser.py`**, **`txt_parser.py`**: Custom ingestion parsers.
  * **`text_normalizer.py`**: Standardizes character sets, spacing, and formatting.
* **`data/`**: Target directory where documents (`.txt`, `.pdf`, `.docx`) are placed for RAG indexing.
* **`test_*.py`**: Test suites to verify individual components (embedder, chunker, parsers, LLM, etc.).

---

### ⚙️ How the Ingestion & Retrieval Pipeline Works

1. **Ingestion**: Documents in the `data/` folder are parsed, cleaned, chunked into custom sizes based on token counts, embedded into 384-dimensional vectors, and indexed in ChromaDB.
2. **Dynamic Routing**: When you ask a query:
   - If the router finds a high semantic similarity (confidence ≥ 0.7) with local documents, it routes to **RAG** to fetch relevant context.
   - If the similarity is low, it routes to the **ReAct Agent**, which decides which tools (Wikipedia, Calculator, Calendar) to call.

---

### 🔑 API Key Configuration
To protect your credentials, all hardcoded API keys have been removed. The system dynamically reads keys from your environment variables:
* **`GEMINI_API_KEY`**: Set your Google Gemini API key.
* **`GEMINI_API_KEYS`**: (Optional) Provide a comma-separated list of keys, and MiniMind will automatically rotate through them when hit by quota/rate limits.

---

### 🚀 Running the Project

1. **Install Dependencies**:
   ```bash
   pip install streamlit chromadb sentence-transformers tiktoken pymupdf python-docx wikipedia
   ```
2. **Configure Your API Key**:
   * **Windows (PowerShell)**:
     ```powershell
     $env:GEMINI_API_KEY="your-api-key-here"
     ```
   * **Windows (CMD)**:
     ```cmd
     set GEMINI_API_KEY=your-api-key-here
     ```
3. **Launch CLI Mode**:
   ```bash
   python main.py
   ```
4. **Launch Streamlit Web UI**:
   ```bash
   streamlit run app.py
   ```
