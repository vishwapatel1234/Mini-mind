import os
from src.prompt_assembler import PromptBuilder
from src.llm_generator import LLMGenerator

# Replace with the API key provided in environment variables
API_KEY = os.environ.get("GEMINI_API_KEY", "")

def run_llm_tests():
    print("Initializing Google Gemini 2.0 Flash Generator...")
    try:
        llm = LLMGenerator(api_key=API_KEY)
    except Exception as e:
        print(f"Failed to initialize generator: {e}")
        return

    # Simulate Top-K retrieved chunks (Pre-assembled)
    mock_chunks = [
        "Machine Learning (ML) is a core subset of AI.",
        "Deep Learning uses artificial neural networks with multiple layers.",
        "Backpropagation is an algorithm used to train neural networks. It computes gradients using the chain rule.",
    ]
    
    print("\n" + "="*50)
    print("TEST A: Question covering IN-CONTEXT knowledge")
    print("="*50)
    
    q1 = "How are neural networks trained computationally?"
    print(f"User Asked: {q1}\n")
    
    # Assembly mimics Phase 6
    prompt_1 = PromptBuilder.build_prompt(q1, mock_chunks)
    
    print("Sending contextual assembled prompt to Gemini...")
    answer_1 = llm.answer_question(prompt_1)
    print(f"\n[Gemini Answer]:\n{answer_1}")
    
    if "Chunk 3" in answer_1 or "chain rule" in answer_1.lower():
         print("\n[Test A Passed] Gemini successfully grounded its answer and cited the context chunk.")
    else:
         print("\n[Test A Failed] Missing citation or context.")


    print("\n" + "="*50)
    print("TEST B: Question querying OUT-OF-CONTEXT knowledge")
    print("="*50)
    
    q2 = "How do I bake a chocolate cake?"
    print(f"User Asked: {q2}\n")
    
    # We pass the EXACT SAME CHUNKS (which have nothing to do with cake)
    prompt_2 = PromptBuilder.build_prompt(q2, mock_chunks)
    
    print("Sending Context/Rule-bound prompt to Gemini to test Anti-Hallucination bounds...")
    answer_2 = llm.answer_question(prompt_2)
    print(f"\n[Gemini Answer]:\n{answer_2}")
    
    # Rule #3 from the prompt template constraint
    if "could not find" in answer_2.lower():
        print("\n[Test B Passed] Gemini successfully adhered to System Constraints and refused to hallucinate!")
    else:
        print("\n[Test B Failed] Gemini broke containment and used outside knowledge.")

if __name__ == "__main__":
    run_llm_tests()
