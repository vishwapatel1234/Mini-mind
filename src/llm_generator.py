import os
from google import genai
from google.genai import types
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

class LLMGenerator:
    """
    Acts as the Reasoning Engine. Uses Google's Gemini Models
    to read the retrieved contexts and generate a strictly grounded answer.
    """
    
    def __init__(self, api_key: str = None, api_keys: list[str] = None, primary_model: str = "gemini-2.5-flash", fallback_model: str = "gemini-1.5-flash"):
        """
        Initializes the Gemini client.
        
        Args:
            api_key: Backwards compatibility for single key.
            api_keys: List of Google AI Studio API keys for rotation.
            primary_model: The target model. User preferred gemini-2.5-flash
            fallback_model: The backup model (gemini-1.5-flash) if limits are exceeded.
        """
        if api_key and not api_keys:
            api_keys = [api_key]
            
        if not api_keys:
            raise ValueError("API keys are required to initialize the LLMGenerator.")
            
        self.api_keys = api_keys
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        
        # Configure the model to be extremely factual (Temperature 0.2)
        # We don't want it to be "creative" during RAG, we want strictly sourced answers.
        self.config = types.GenerateContentConfig(
            temperature=0.2,
        )

    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3), reraise=True)
    def _call_gemini_with_backoff(self, model: str, finalized_prompt: str) -> str:
        """
        Internal helper to execute the API call with exponential backoff on exceptions
        (like temporary network issues). Will also rotate through API keys.
        """
        last_error = None
        for i, key in enumerate(self.api_keys):
            try:
                os.environ["GEMINI_API_KEY"] = key
                client = genai.Client()
                response = client.models.generate_content(
                    model=model,
                    contents=finalized_prompt,
                    config=self.config
                )
                return response.text
            except Exception as e:
                last_error = e
                print(f"[LLMGenerator] API Key {i+1}/{len(self.api_keys)} failed for model {model}: {e}")
                continue # Try the next API key
                
        raise last_error # Raise if all keys fail so `@retry` or fallback logic can catch it

    def answer_question(self, finalized_prompt: str) -> str:
        """
        Submits the fully assembled prompt (System Rules + Context + Question)
        to Gemini. Implements exponential backoff on the primary model, and 
        automatic fallback if the primary model fails permanently.
        """
        try:
            print(f"Attempting generation with Primary Model: {self.primary_model} (w/ Backoff)...")
            return self._call_gemini_with_backoff(self.primary_model, finalized_prompt)
            
        except Exception as e:
            error_msg = str(e)
            print(f"Primary Model permanent failure after retries: {error_msg}")
            
            # Fallback for Quota Exceeded (429) or Model Not Found (404)
            print(f"\n=> Automatically falling back to backup model: {self.fallback_model} (w/ Backoff)...")
            try:
                return self._call_gemini_with_backoff(self.fallback_model, finalized_prompt)
            except Exception as fallback_e:
                return f"Error: Both Primary and Fallback models failed after retries. Details: {str(fallback_e)}"
