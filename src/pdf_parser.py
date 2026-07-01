import os
import re
from collections import Counter
import fitz  # PyMuPDF
from src.text_normalizer import TextCleaner

class PDFParser:
    def __init__(self, reject_scanned=True, remove_headers_footers=True):
        self.reject_scanned = reject_scanned
        self.remove_headers_footers = remove_headers_footers
        
    def _is_scanned(self, doc: fitz.Document) -> bool:
        """
        Heuristic to detect if a PDF is scanned.
        Checks the first few pages: if there is no text but there are images.
        """
        pages_to_check = min(3, len(doc))
        has_images = False
        
        for i in range(pages_to_check):
            page = doc[i]
            text = page.get_text()
            if text.strip():
                return False # Found actual text, probably not a pure scanned PDF
            
            # Check if page has images
            if page.get_images(full=True):
                has_images = True
                
        # If no text found on first few pages, but images are present, likely scanned
        return has_images

    def _clean_block_text(self, text: str) -> str:
        # Regex cleaning for repeated titles or page numbers
        # Remove standalone "Page N" or numbers
        if re.search(r'^(page\s*\d+|\d+)$', text.strip(), re.IGNORECASE):
            return ""
        return text

    def _extract_and_sort_blocks(self, page: fitz.Page) -> list:
        """
        Extracts text blocks and sorts them to approximate reading flow.
        Sorts by Y coordinate first, then X coordinate.
        """
        blocks = page.get_text("blocks")
        
        # A block is a tuple: (x0, y0, x1, y1, "lines in block", block_no, block_type)
        # We only care about text blocks (block_type == 0)
        text_blocks = [b for b in blocks if b[6] == 0]
        
        # Sort by vertical position (y0), with a small tolerance to group same lines, then by horizontal (x0)
        # Tolerance of 10 points
        text_blocks.sort(key=lambda b: (round(b[1] / 10), b[0]))
        
        block_texts = []
        page_height = page.rect.height
        
        for b in text_blocks:
            y0, y1 = b[1], b[3]
            text = b[4]
            
            # Position-based removal of headers and footers
            if self.remove_headers_footers:
                # If block is in top 5% or bottom 5% of page
                if y0 < page_height * 0.05 or y1 > page_height * 0.95:
                    continue  # Skip header/footer
                    
            cleaned_text = self._clean_block_text(text)
            if cleaned_text.strip():
                block_texts.append(cleaned_text.strip())
                
        return block_texts

    def parse(self, file_path: str) -> str:
        """
        Parses a PDF file.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        doc = fitz.open(file_path)
        
        if self.reject_scanned and self._is_scanned(doc):
            raise ValueError("This PDF appears to be scanned. Please upload a text-based PDF.")
            
        all_blocks = []
        
        # Step 1: Extract all text blocks across pages
        for page in doc:
            page_blocks = self._extract_and_sort_blocks(page)
            all_blocks.extend(page_blocks)
        
        # Step 2: Frequency filtering for Headers/Footers
        if self.remove_headers_footers and all_blocks:
            # Count exact block matches
            block_counts = Counter(all_blocks)
            # If a block appears on > 50% of pages (assuming max 1 per page), it's likely a header/footer
            # Or simplified: if it appears more than 3 times
            threshold = max(3, len(doc) // 2) 
            # Filter out blocks that exceed the frequency threshold
            # Be careful not to filter out short common blocks like "Introduction"
            filtered_blocks = []
            for b in all_blocks:
                # Mostly filter out long repeating lines or very frequent short lines that look like footers
                if block_counts[b] >= threshold and len(b) < 100:
                    continue
                filtered_blocks.append(b)
            all_blocks = filtered_blocks

        # Step 3: Combine and Normalize
        raw_text = '\n\n'.join(all_blocks)
        
        # Apply text normalizer rules (broken line breaks, whitespace)
        final_text = TextCleaner.normalize(raw_text)
        
        return final_text
