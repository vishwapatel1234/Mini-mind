import os
from src.text_normalizer import TextCleaner

class TXTParser:
    @staticmethod
    def parse(file_path: str) -> str:
        """
        Parses a plain text file.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
            
        return TextCleaner.normalize(text)
