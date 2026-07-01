import re
import unicodedata

class TextCleaner:
    """
    Advanced text cleaning pipeline to normalize extraction artifacts
    and prepare text for high-quality RAG embeddings.
    """
    
    @staticmethod
    def _unicode_normalization(text: str) -> str:
        """
        STEP 1 - Unicode Normalization:
        Standardizes unicode forms, converts special characters,
        and removes invisible characters.
        """
        # Standardize Unicode (NFKC normalizes characters like ligatures naturally)
        text = unicodedata.normalize('NFKC', text)
        
        # Replace smart quotes and special dashes with standard ascii variants
        replacements = {
            '“': '"', '”': '"', '”': '"', 
            "‘": "'", "’": "'", "`": "'",
            "–": "-", "—": "-", "―": "-",
            "…": "...", "•": "-"
        }
        for k, v in replacements.items():
            text = text.replace(k, v)
        
        # Remove zero-width spaces, soft hyphens, and invisible control characters
        text = re.sub(r'[\u200B\u200C\u200D\uFEFF\xad]', '', text)
        
        return text

    @staticmethod
    def _whitespace_normalization(text: str) -> str:
        """
        STEP 2 - Whitespace Normalization (Highest ROI):
        Collapses multiple spaces, normalizes tabs, reduces excessive newlines.
        """
        # Convert tabs to spaces
        text = text.replace('\t', ' ')
        
        # Collapse multiple spaces into a single space (ignoring newlines)
        text = re.sub(r'[ ]{2,}', ' ', text)
        
        # Reduce 3 or more newlines to double newlines (to preserve parargraphs but not massive gaps)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Trim leading and trailing spaces per line
        lines = [line.strip() for line in text.split('\n')]
        return '\n'.join(lines)

    @staticmethod
    def _broken_line_repair(text: str) -> str:
        """
        STEP 3 - Broken Line Repair:
        Heuristics to join lines that were incorrectly split by PDF bounding boxes.
        """
        lines = text.split('\n')
        if not lines:
            return text
            
        repaired_lines = []
        i = 0
        while i < len(lines):
            current_line = lines[i]
            
            # Look ahead to next non-empty line
            next_line_idx = i + 1
            while next_line_idx < len(lines) and not lines[next_line_idx].strip():
                next_line_idx += 1
                
            if next_line_idx < len(lines):
                next_line = lines[next_line_idx]
                
                # Heuristic 1: Mid-word hyphen detection
                if current_line.endswith('-'):
                    current_line = current_line[:-1] + next_line
                    i = next_line_idx # Skip next line as we pulled it up
                    lines[i] = current_line # update for potential cascading merges
                    continue
                    
                # Heuristic 2 & 3: Sentence continuation / Short line merge
                # Check current line end: no sentence-ending punctuation
                has_sentence_end = re.search(r'[.?!:;]\s*$', current_line)
                
                # Check next line start: lowercase letter, or current line is very short without punctuation (bad break)
                next_starts_lowercase = next_line.strip() and next_line.strip()[0].islower()
                is_short_line = len(current_line.split()) <= 4 and not has_sentence_end
                
                if (not has_sentence_end and next_starts_lowercase) or (is_short_line and not has_sentence_end and next_line):
                    # Join with space
                    current_line = current_line + ' ' + next_line
                    i = next_line_idx
                    lines[i] = current_line
                    continue
            
            repaired_lines.append(current_line)
            i += 1
            
        return '\n'.join(repaired_lines)

    @staticmethod
    def _header_footer_page_removal(text: str) -> str:
        """
        STEP 4 & 5 - Header/Footer & Page Number Removal:
        Removes noisy page boundaries from extracted raw text strings.
        (Note: positional/frequency removal is mostly done at PDFParser level,
         this catches left-over text artifacts).
        """
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            trimmed = line.strip()
            # Remove standalone numbers (usually page numbers)
            if re.match(r'^\d+$', trimmed):
                continue
            # Remove "Page X" or "Page X of Y" patterns (even if they have a prefix)
            if re.search(r'(?i)^(.*?[-|—|–]\s*)?page\s+\d+(\s+of\s+\d+)?$', trimmed):
                continue
            # Note: For full frequency analysis of headers across pages, this requires knowledge 
            # of page breaks from the parser. Since TextCleaner operates on flat raw_text, 
            # we rely on the parser to do frequency filtering but catch numeric outliers here.
            
            cleaned_lines.append(line)
            
        return '\n'.join(cleaned_lines)

    @staticmethod
    def _junk_character_removal(text: str) -> str:
        """
        STEP 6 - Junk Character Removal:
        Removes isolated symbols, extraction artifacts, and non-printable items.
        """
        # Remove "Replacement character" () standard unicode artifact
        text = text.replace('', '')
        
        # Remove lines that are just a single solitary punctuation or random symbol like bullet dots
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            trimmed = line.strip()
            if len(trimmed) == 1 and re.match(r'^[^\w\s]$', trimmed):
                # E.g., a line with just "-", "*", or "."
                continue
            cleaned_lines.append(line)
        text = '\n'.join(cleaned_lines)
        
        # Normalize chained punctuation like "...." to "..."
        text = re.sub(r'\.{4,}', '...', text)
        
        return text

    @staticmethod
    def _paragraph_reconstruction(text: str) -> str:
        """
        STEP 7 - Paragraph Reconstruction (Optional but Powerful):
        Merges related lines into cohesive paragraphs while preserving semantic breaks.
        """
        # Split by explicit double newlines (which denote logical paragraphs)
        blocks = text.split('\n\n')
        reconstructed_blocks = []
        
        for block in blocks:
            lines = block.split('\n')
            if not lines:
                continue
                
            merged_paragraph = []
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                    
                # If it's the start of a list item (e.g. "- ", "* ", "1. "), force a newline before it
                is_list_item = re.match(r'^(\-|\*|\d+\.)\s+', stripped)
                
                if not merged_paragraph:
                    merged_paragraph.append(stripped)
                else:
                    if is_list_item:
                        # Append explicitly as a new line break for the list item
                        merged_paragraph.append('\n' + stripped)
                    else:
                        # Otherwise merge it into the running paragraph context block with a space
                        # Check last char of merged paragraph to avoid double spaces
                        last_segment = merged_paragraph[-1]
                        if last_segment and not last_segment.endswith(' ') and not last_segment.endswith('\n'):
                            merged_paragraph.append(' ' + stripped)
                        else:
                            merged_paragraph.append(stripped)
            
            # Join fragments of the block
            reconstructed_blocks.append(''.join(merged_paragraph))
            
        return '\n\n'.join(reconstructed_blocks)

    @classmethod
    def normalize(cls, text: str) -> str:
        """
        Applies the full 7-step professional text cleaning pipeline.
        """
        # Ensure we have a string
        if not text: return ""
        
        text = cls._unicode_normalization(text)
        text = cls._whitespace_normalization(text)
        text = cls._header_footer_page_removal(text)
        text = cls._junk_character_removal(text)
        text = cls._broken_line_repair(text)
        text = cls._paragraph_reconstruction(text)
        
        # Final whitespace trim just in case reconstruction added extra spaces
        return text.strip()
