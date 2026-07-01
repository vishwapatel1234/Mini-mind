import os
from src.document_parser import DocumentParser

def run_test():
    files_to_test = [
        r"d:\Trentiums\MiniMind\data\minimind_notes.txt",
        r"d:\Trentiums\MiniMind\data\minimind_notes.docx",
        r"d:\Trentiums\MiniMind\data\minimind_long_reference_guide.pdf"
    ]
    
    for file_path in files_to_test:
        print(f"\n{'='*50}")
        print(f"Testing Extract from: {os.path.basename(file_path)}")
        print(f"{'='*50}")
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            continue
            
        try:
            raw_text = DocumentParser.parse(file_path)
            print("Extraction Successful! First 500 characters:\n")
            print(raw_text[:500])
            print(f"\n... [Total extracted length: {len(raw_text)} chars]")
        except Exception as e:
            print(f"Error extracting {os.path.basename(file_path)}: {e}")

if __name__ == "__main__":
    run_test()
