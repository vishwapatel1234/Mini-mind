import os
from google import genai
from google.genai import types
from src.vector_db import ChromaDBStore

class NotesGenerator:
    """
    Mode 2 Feature: Study Notes Generator.
    Operates in parallel to the Document Retriever. Instead of answering a specific 
    RAG question, it fetches bulk context from the database and forcefully compresses 
    it into highly structured, formatted markdown notes for the user to study from.
    """
    
    # Strict prompt to prevent essay generation and hallucination.
    SYSTEM_TEMPLATE = """You are an expert Educational Summarizer. 
Your objective is to read the provided Document Extracts and convert them into 
structured, professional Study Notes. 

RULES:
1. Output MUST strictly follow this exact markdown structure:
   - ## Key Concepts
   - ## Important Points
   - ## Summary
2. Under "Key Concepts" and "Important Points", you MUST use concise bullet points.
3. Do not invent information. Use ONLY facts found in the provided Document Extracts.
4. Do not write introductory or conversational filler. Begin directly with the first section header.
5. Keep descriptions clinical, analytical, and brief.

DOCUMENT EXTRACTS:
{context}

STUDY NOTES:"""

    def __init__(self, api_keys: list[str] = None, db_store: ChromaDBStore = None, model_name: str = "gemini-2.5-flash", max_chunks: int = 20):
        """
        Initializes the Notes Generator.
        Args:
            api_keys: Array of Google API keys to cycle through upon Rate Limits.
            db_store: The existing Vector Database containing the document.
            model_name: The Gemini model version.
            max_chunks: To prevent Context Window overflows, limits the amount of text extracted.
        """
        if not api_keys:
            raise ValueError("API keys are required to initialize the NotesGenerator.")
        if not db_store:
            raise ValueError("A ChromadbStore instance is required.")
            
        self.api_keys = api_keys
        self.db_store = db_store
        self.model_name = model_name
        self.max_chunks = max_chunks
        
        # Rule 3 Enforcement: Low Temperature for factual summarization (Not 0.0 because it's not a single syntax equation)
        self.config = types.GenerateContentConfig(
            temperature=0.1,
        )

    def generate_notes(self) -> str:
        """
        Pulls exactly N chunks from the database, builds the massive prompt, 
        and extracts structured notes via Gemini. Survives Quota crashes.
        """
        try:
            # Step 1: Extract Bulk Context (Bypassing Semantic Search entirely)
            results = self.db_store.collection.get(limit=self.max_chunks)
            documents = results.get("documents", [])
            
            if not documents:
                return "Error: No documents found in the database. Please ingest files first."
                
            # Compress chunks into a single readable block.
            joined_context = "\n\n---NEXT EXTRACT---\n\n".join(documents)
            
        except Exception as e:
            return f"Error retrieving text from Database: {e}"

        # Step 2: Build the specialized Prompt
        prompt = self.SYSTEM_TEMPLATE.format(context=joined_context)

        # Step 3: LLM Generation Loop
        last_error = None
        for i, key in enumerate(self.api_keys):
            try:
                os.environ["GEMINI_API_KEY"] = key
                client = genai.Client()
                
                print(f"[NotesGenerator] Sending Top {len(documents)} logic blocks to Gemini {self.model_name}...")
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=self.config
                )
                
                return response.text.strip()
                
            except Exception as e:
                last_error = e
                print(f"[NotesGenerator] API Key {i+1}/{len(self.api_keys)} failed: {e}")
                continue
                
        return f"Error: All {len(self.api_keys)} API keys failed to generate notes. {last_error}"
