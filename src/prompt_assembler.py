from typing import List

class PromptBuilder:
    """
    Responsible for shaping the retrieved chunks and the user's question
    into a strict, finalized framework designed to prevent LLM hallucination.
    """
    
    # The Exact Prompt Constraints specified for Gemini 
    SYSTEM_TEMPLATE = """You are MiniMind, a precise and reliable document assistant. 
You must follow these rules strictly: 
1. Answer ONLY using the provided context. 
2. Do NOT use any external or prior knowledge. 
3. If the answer is not clearly present in the context, say: 
"I could not find this in the provided document." 
4. Be concise and factual. 
5. When possible, cite the source chunk numbers in brackets like [Chunk 2]. 
6. Do NOT make assumptions or hallucinate. 
7. If the question is unrelated to the context, politely refuse. 
CONTEXT: -------- 
{context_block}-------- 
USER QUESTION: -------------- 
{user_question} -------------- 
ANSWER: 
Provide a clear, concise answer based ONLY on the context above. 
Include chunk citations where relevant. 
If the answer is missing, say you could not find it."""

    @staticmethod
    def _format_context_block(chunks: List[str]) -> str:
        """
        Step 2 - Format Context Block.
        Concatenates chunks with clear [Chunk X] separators for strict citation ability.
        """
        formatted_chunks = []
        for i, chunk_text in enumerate(chunks, 1):
            formatted_chunks.append(f"[Chunk {i}] \n{chunk_text} \n")
            
        return "".join(formatted_chunks)

    @staticmethod
    def build_prompt(user_question: str, retrieved_chunks: List[str]) -> str:
        """
        Step 3 - Inject into Prompt Template.
        Combines system rules, formatted context, and the user question.
        Returns the final string payload ready for the LLM.
        """
        context_block = PromptBuilder._format_context_block(retrieved_chunks)
        
        final_prompt = PromptBuilder.SYSTEM_TEMPLATE.format(
            context_block=context_block,
            user_question=user_question
        )
        
        return final_prompt
