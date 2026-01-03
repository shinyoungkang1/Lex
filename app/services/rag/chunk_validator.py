"""
Chunk content validation to prevent junk chunks.

Validates chunk content quality and determines whether to keep, merge, or discard.
Catches page numbers, short headers, and other non-meaningful content.
"""

import re
from enum import Enum
from typing import List


class ChunkDisposition(Enum):
    """Action to take for a chunk based on content validation."""
    KEEP = "keep"
    MERGE_PREV = "merge_prev"  # Merge with previous chunk
    MERGE_NEXT = "merge_next"  # Merge with next chunk (for headers)
    DISCARD = "discard"


class ChunkValidator:
    """
    Validates chunk content quality to prevent junk chunks.

    Designed for legal documents where page numbers, section markers,
    and short headers are common artifacts that should not become
    standalone chunks with embeddings.
    """

    # Page number patterns - DISCARD
    PAGE_NUMBER_PATTERNS = [
        r'^(page\s*)?\d+(\s*(of|\/)\s*\d+)?$',      # "5", "Page 5", "5 of 20"
        r'^[A-Z]?\s*[-–—]\s*\d+\s*[-–—]?$',         # "A-1", "- 12 -"
        r'^\d+\s*[-–—]\s*\d+$',                      # "12-1" (exhibit page)
        r'^[\(\[]\d+[\)\]]$',                        # "(5)", "[12]"
        r'^\d+\.$',                                  # "5."
    ]

    # Header patterns - MERGE_NEXT (attach to following content)
    HEADER_PATTERNS = [
        r'^(ARTICLE|SECTION|EXHIBIT|SCHEDULE|APPENDIX|ANNEX)\s+[IVXLCDM\d]+',
        r'^(ARTICLE|SECTION|EXHIBIT|SCHEDULE|APPENDIX|ANNEX)\s+\w+$',
        r'^(RECITALS?|WITNESSETH|WHEREAS|PREAMBLE|DEFINITIONS?)$',
        r'^(PART|CHAPTER|DIVISION)\s+[IVXLCDM\d]+',
        r'^(TABLE OF CONTENTS|INDEX|SIGNATURE PAGE)$',
    ]

    def __init__(
        self,
        min_chars: int = 100,
        min_words: int = 8,
        min_alpha_ratio: float = 0.4
    ):
        """
        Initialize validator with thresholds.

        Args:
            min_chars: Minimum character count for standalone chunk
            min_words: Minimum word count (words with 3+ chars)
            min_alpha_ratio: Minimum ratio of alphabetic characters
        """
        self.min_chars = min_chars
        self.min_words = min_words
        self.min_alpha_ratio = min_alpha_ratio

        # Compile patterns for efficiency
        self._page_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.PAGE_NUMBER_PATTERNS
        ]
        self._header_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.HEADER_PATTERNS
        ]

    def validate(self, content: str) -> ChunkDisposition:
        """
        Determine what to do with this content.

        Args:
            content: The chunk content to validate

        Returns:
            ChunkDisposition indicating whether to keep, merge, or discard
        """
        text = content.strip()

        # Empty content
        if not text:
            return ChunkDisposition.DISCARD

        # Check for page numbers (discard)
        if self._is_page_number(text):
            return ChunkDisposition.DISCARD

        # Check for headers (merge with next)
        if self._is_header(text):
            return ChunkDisposition.MERGE_NEXT

        # Check minimum viable content
        if not self._has_minimum_content(text):
            # Short but has some real words - merge with previous
            if re.search(r'[a-zA-Z]{3,}', text):
                return ChunkDisposition.MERGE_PREV
            else:
                return ChunkDisposition.DISCARD

        return ChunkDisposition.KEEP

    def _is_page_number(self, text: str) -> bool:
        """Check if text is just a page number or page marker."""
        # Quick length check - page numbers are short
        if len(text) > 30:
            return False

        # Check against page number patterns
        for pattern in self._page_patterns:
            if pattern.match(text):
                return True

        # Also catch pure numeric content
        if text.replace(' ', '').replace('-', '').replace('.', '').isdigit():
            return True

        return False

    def _is_header(self, text: str) -> bool:
        """Check if text is a section header that should merge with next."""
        # Headers are typically short
        if len(text) > 100:
            return False

        # Check header patterns
        for pattern in self._header_patterns:
            if pattern.match(text):
                return True

        # All caps short text (like "TERMINATION", "CONFIDENTIALITY")
        if len(text) < 50 and text.isupper() and text.replace(' ', '').isalpha():
            return True

        return False

    def _has_minimum_content(self, text: str) -> bool:
        """Check if text has enough content to be a meaningful chunk."""
        # Character count
        if len(text) < self.min_chars:
            return False

        # Word count (words with 3+ characters)
        words = [w for w in text.split() if len(w) >= 3]
        if len(words) < self.min_words:
            return False

        # Alpha ratio (prevent chunks that are mostly numbers/symbols)
        if len(text) > 0:
            alpha_chars = sum(1 for c in text if c.isalpha())
            if alpha_chars / len(text) < self.min_alpha_ratio:
                return False

        return True

    def filter_chunks(self, chunks: List[dict]) -> List[dict]:
        """
        Filter and merge a list of chunks based on validation.

        This is a convenience method that handles the merge logic.

        Args:
            chunks: List of chunk dicts with 'content' key

        Returns:
            Filtered list with merges applied
        """
        result = []
        pending_header = None

        for chunk in chunks:
            content = chunk.get('content', '')
            disposition = self.validate(content)

            if disposition == ChunkDisposition.DISCARD:
                continue

            elif disposition == ChunkDisposition.MERGE_NEXT:
                # Save header to prepend to next chunk
                pending_header = content
                continue

            elif disposition == ChunkDisposition.MERGE_PREV:
                # Append to previous chunk if exists
                if result:
                    result[-1]['content'] += "\n\n" + content
                continue

            else:  # KEEP
                # Prepend any pending header
                if pending_header:
                    content = pending_header + "\n\n" + content
                    chunk = chunk.copy()
                    chunk['content'] = content
                    pending_header = None

                result.append(chunk)

        return result
