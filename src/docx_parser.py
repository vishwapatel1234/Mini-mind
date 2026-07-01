import os
import docx
from src.text_normalizer import TextCleaner

class DOCXParser:
    @staticmethod
    def parse(file_path: str) -> str:
        """
        Parses a DOCX file using python-docx.
        Extracts text cleanly joining paragraphs.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        doc = docx.Document(file_path)
        
        paragraphs = []
        for p in doc.paragraphs:
            text = p.text.strip()
            if text:
                paragraphs.append(text)
                
        raw_text = '\n\n'.join(paragraphs)
        return TextCleaner.normalize(raw_text)
