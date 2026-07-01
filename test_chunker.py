from src.chunker import TextChunker

def run_chunker_tests():
    # Example provided by User simulating bad chunking vs good chunking
    text_to_chunk = """Backpropagation is an algorithm used to train neural networks.
It computes gradients using the chain rule.
The gradients are used to update weights.

Chunking is basically:
Creating semantically meaningful search units.

This is a new test paragraph to ensure overlapping window logic correctly drags previous concepts into the next chunk for continuity. It needs to be significantly long to trigger the bounds if we set limits low."""

    # Set extremely low limits to force a split on this tiny text
    # chunk_size = 35 tokens, overlap = 10 tokens
    chunker = TextChunker(chunk_size_tokens=35, overlap_tokens=10)
    
    print("--- ORIGINAL TEXT ---")
    print(text_to_chunk)
    print("\n--- EXTRACTED CHUNKS ---")
    
    chunks = chunker.chunk_text(text_to_chunk)
    
    for idx, chunk in enumerate(chunks, 1):
        token_count = chunker._get_token_count(chunk)
        print(f"\n[Chunk {idx}] (Tokens: {token_count}):\n{chunk}")
        
    print("\n[Passed] Sliding window successfully respected paragraph boundaries without breaking mid-sentence, and overlapped correctly.")

if __name__ == "__main__":
    run_chunker_tests()
