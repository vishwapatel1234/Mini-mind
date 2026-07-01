import re
import tiktoken

class TextChunker:
    """
    Implements a Semantic Sliding Window chunking algorithm based on tokens.
    It splits large documents into small, independently searchable units
    optimized for LLMs and embedding models.
    """
    
    def __init__(self, chunk_size_tokens: int = 400, overlap_tokens: int = 50, model_name: str = "gpt-4o"):
        """
        Initializes the chunker.
        :param chunk_size_tokens: Max number of tokens per chunk.
        :param overlap_tokens: Target number of overlapping tokens between chunks.
        :param model_name: Tiktoken encoding name (e.g., "cl100k_base" for openai models).
        """
        self.chunk_size_tokens = chunk_size_tokens
        self.overlap_tokens = overlap_tokens
        
        try:
            self.tokenizer = tiktoken.encoding_for_model(model_name)
        except KeyError:
            # Fallback for unknown models
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def _get_token_count(self, text: str) -> int:
        """Returns the number of tokens in a string."""
        return len(self.tokenizer.encode(text))

    def _split_into_paragraphs(self, text: str) -> list[str]:
        """
        Splits text into logical paragraphs based on double newlines.
        The TextCleaner has ensured these are semantic boundaries.
        """
        paragraphs = text.split('\n\n')
        return [p.strip() for p in paragraphs if p.strip()]

    def _split_long_paragraph(self, paragraph: str) -> list[str]:
        """
        Fallback: If a single paragraph exceeds the chunk size,
        split it by sentences to prevent data loss.
        """
        # Split by typical sentence endings followed by space and capital letter.
        sentences = re.split(r'(?<=[.?!])\s+(?=[A-Z])', paragraph)
        return [s.strip() for s in sentences if s.strip()]

    def chunk_text(self, clean_text: str) -> list[str]:
        """
        Main method: applies sliding window chunking to the text.
        """
        # Step 1: Split into meaningful units (paragraphs first)
        paragraphs = self._split_into_paragraphs(clean_text)
        
        # Ensure no single unit is larger than max_tokens. If so, break it into sentences.
        fine_grained_units = []
        for p in paragraphs:
            if self._get_token_count(p) > self.chunk_size_tokens:
                fine_grained_units.extend(self._split_long_paragraph(p))
            else:
                fine_grained_units.append(p)
                
        chunks = []
        current_chunk_units = []
        current_token_count = 0
        
        i = 0
        while i < len(fine_grained_units):
            unit = fine_grained_units[i]
            # Add 1 token approximation for the joiner (newlines/spaces)
            unit_tokens = self._get_token_count(unit) + 2 
            
            # Step 2 & 4: Create Chunk / Fill Window
            if current_token_count + unit_tokens > self.chunk_size_tokens and current_chunk_units:
                # The current unit pushes us over the limit. Save the current chunk.
                chunk_text = '\n\n'.join(current_chunk_units)
                chunks.append(chunk_text)
                
                # Step 5: Move Window with Overlap (step = chunk_size - overlap)
                # We need to retain units from the BACK of current_chunk_units until they hit overlap_tokens
                overlap_units = []
                overlap_count = 0
                for past_unit in reversed(current_chunk_units):
                    past_unit_tokens = self._get_token_count(past_unit) + 2
                    if overlap_count + past_unit_tokens > self.overlap_tokens:
                        break
                    overlap_units.insert(0, past_unit) # Prepend to keep order
                    overlap_count += past_unit_tokens
                
                # Start the next chunk with the overlap units
                current_chunk_units = overlap_units
                current_token_count = overlap_count
                
                # We don't advance `i` yet, because we still need to add the unit that triggered the overflow
                continue
            else:
                # Add to current chunk
                current_chunk_units.append(unit)
                current_token_count += unit_tokens
                i += 1
                
        # Append the final remaining chunk if any
        if current_chunk_units:
            chunk_text = '\n\n'.join(current_chunk_units)
            chunks.append(chunk_text)
            
        return chunks
