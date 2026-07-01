import os
from google import genai
from google.genai import types

class QueryRewriter:
    """
    Acts as a semantic normalization layer.
    Takes messy, vague, or short user queries and rewrites them into
    standalone, highly effective search sequences for better Vector Retrieval.
    """
    
    # The STRICT system prompt ensuring it only rewrites, never answers.
    SYSTEM_TEMPLATE = """You are an internal Search Query Optimizer. 
Your ONLY job is to rewrite the user's input into a clean, standalone search query optimized for semantic vector searching.

RULES:
1. Preserve meaning: Do not change the fundamental intent of the query.
2. Keep it concise: Output EXACTLY ONE single sentence. No explanations, no introductory text like 'Here is the rewrite:'.
3. DO NOT ANSWER THE QUESTION: Never provide the factual answer. Only output the question/search query itself.
4. Expand abbreviations if obvious (e.g. 'ML' -> 'Machine Learning').
5. Remove conversational filler (e.g. 'Can you tell me about', 'Explain simply').

EXAMPLES:
User: "Explain this simply" -> Rewrite: "Explain the main topic in simple terms"
User: "How does it work?" -> Rewrite: "How does the system work?"
User: "Backprop?" -> Rewrite: "What is Backpropagation?"
User: "How neural net learn" -> Rewrite: "How do neural networks learn?"
User: "Who is CEO of Microsoft?" -> Rewrite: "Who is the current CEO of Microsoft?"
User Input: {user_input}

Recent Conversation History (For Context ONLY, do not answer these):
{chat_history}

Rewrite:"""

    def __init__(self, api_key: str = None, api_keys: list[str] = None, model_name: str = "gemini-2.5-flash"):
        """
        Initializes the Rewriter. Inherits the exact same API Array logic
        as the LLMGenerator and MiniAgent to survive Quota Limits.
        """
        if api_key and not api_keys:
            api_keys = [api_key]
            
        if not api_keys:
            raise ValueError("API keys are required to initialize the QueryRewriter.")
            
        self.api_keys = api_keys
        self.model_name = model_name
        
        # Rule 4 Enforcement: Extremely Low Temperature for deterministic rewriting
        self.config = types.GenerateContentConfig(
            temperature=0.0,
        )

    def rewrite(self, user_question: str, chat_history: str = "") -> str:
        """
        Takes the raw user question and optional conversational history, 
        loops through API keys to handle quotas, and returns the mathematically optimized search string.
        """
        prompt = self.SYSTEM_TEMPLATE.format(
            user_input=user_question,
            chat_history=chat_history if chat_history else "No previous history."
        )
        
        last_error = None
        for i, key in enumerate(self.api_keys):
            try:
                os.environ["GEMINI_API_KEY"] = key
                client = genai.Client()
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=self.config
                )
                
                rewritten_text = response.text.strip()
                
                # Safety fallback: If the LLM goes rogue and returns empty or massive paragraphs, 
                # we just return the original user question gracefully.
                if not rewritten_text or len(rewritten_text) > 200:
                    return user_question
                    
                return rewritten_text
                
            except Exception as e:
                last_error = e
                print(f"[QueryRewriter] API Key {i+1}/{len(self.api_keys)} failed: {e}")
                continue
                
        # If all API keys fail to rewrite (Quota Exhaustion), 
        # fail GRACEFULLY by just returning the original question!
        # Do not crash the app, just skip the rewriting layer.
        print(f"[QueryRewriter] All API keys exhausted. Falling back to original user query.")
        return user_question
