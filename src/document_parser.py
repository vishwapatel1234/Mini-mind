import os
from src.pdf_parser import PDFParser
from src.docx_parser import DOCXParser
from src.txt_parser import TXTParser

class DocumentParser:
    """
    Main entry point for parsing documents.
    Routes to the correct parser based on file extension.
    """
    
    @staticmethod
    def parse(file_path: str) -> str:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        
        if ext == '.pdf':
            parser = PDFParser()
            return parser.parse(file_path)
        elif ext == '.docx':
            return DOCXParser.parse(file_path)
        elif ext == '.txt':
            return TXTParser.parse(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")
