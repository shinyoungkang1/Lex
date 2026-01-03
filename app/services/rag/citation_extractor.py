"""
Citation and structure extraction for legal documents.

Extracts:
1. Internal references (Section 3.2, Article IV, Exhibit A)
2. Legal citations (UCC § 2-309, 17 U.S.C. § 107)
3. Case citations (Smith v. Jones, 123 F.3d 456)
4. Document structure (Articles, Sections, Subsections)
"""

import re
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from enum import Enum

logger = logging.getLogger(__name__)


class CitationType(str, Enum):
    """Types of citations found in legal documents."""
    INTERNAL = "internal"  # Section 3.2, Article IV
    STATUTE = "statute"  # UCC § 2-309, 17 U.S.C. § 107
    CASE_LAW = "case_law"  # Smith v. Jones
    REGULATION = "regulation"  # 17 CFR § 230.501
    CONTRACT_CLAUSE = "contract_clause"  # Clause 4.1(a)
    DEFINITION = "definition"  # "Confidential Information" means...
    EXHIBIT = "exhibit"  # Exhibit A, Schedule 1


@dataclass
class ExtractedCitation:
    """A citation found in text."""
    citation_type: CitationType
    text: str  # The citation text as found
    normalized: str  # Normalized form for matching
    start_char: int
    end_char: int
    context: str = ""  # Surrounding text for context


@dataclass
class StructureNode:
    """A node in the document structure hierarchy."""
    level: int  # 0=doc, 1=article, 2=section, 3=subsection, 4=clause
    label: str  # "Article III", "Section 4.2"
    title: str  # "Representations and Warranties"
    start_char: int
    end_char: int
    children: List["StructureNode"] = field(default_factory=list)


class CitationExtractor:
    """Extract citations and references from legal text."""

    # Internal reference patterns
    SECTION_PATTERN = re.compile(
        r'\b(?:Section|Sec\.?|§)\s*(\d+(?:\.\d+)*(?:\([a-z]\))?)',
        re.IGNORECASE
    )
    ARTICLE_PATTERN = re.compile(
        r'\b(?:Article|Art\.?)\s+([IVXLCDM]+|\d+)',
        re.IGNORECASE
    )
    EXHIBIT_PATTERN = re.compile(
        r'\b(?:Exhibit|Schedule|Annex|Appendix)\s+([A-Z]|\d+)',
        re.IGNORECASE
    )
    CLAUSE_PATTERN = re.compile(
        r'\b(?:Clause|Paragraph|Para\.?)\s*(\d+(?:\.\d+)*(?:\([a-z]\))?)',
        re.IGNORECASE
    )

    # Statute patterns
    USC_PATTERN = re.compile(
        r'\b(\d+)\s+U\.?S\.?C\.?\s*§?\s*(\d+(?:\([a-z]\))?)',
        re.IGNORECASE
    )
    CFR_PATTERN = re.compile(
        r'\b(\d+)\s+C\.?F\.?R\.?\s*§?\s*(\d+(?:\.\d+)?)',
        re.IGNORECASE
    )
    UCC_PATTERN = re.compile(
        r'\bU\.?C\.?C\.?\s*§?\s*(\d+-\d+)',
        re.IGNORECASE
    )
    STATE_STATUTE_PATTERN = re.compile(
        r'\b([A-Z][a-z]+\.?)\s+(?:Rev\.?\s+)?(?:Stat\.?|Code|Laws?)\s*§?\s*(\d+(?:\.\d+)?)',
        re.IGNORECASE
    )

    # Case citation pattern (simplified)
    CASE_PATTERN = re.compile(
        r'\b([A-Z][a-zA-Z\'\-]+(?:\s+[A-Z][a-zA-Z\'\-]+)*)\s+v\.?\s+([A-Z][a-zA-Z\'\-]+(?:\s+[A-Z][a-zA-Z\'\-]+)*)',
    )
    CASE_REPORTER_PATTERN = re.compile(
        r'\b(\d+)\s+(F\.\d*d?|S\.?\s*Ct\.?|U\.S\.|Cal\.\s*\d*d?|N\.Y\.\s*\d*d?)\s+(\d+)',
        re.IGNORECASE
    )

    # Definition pattern
    DEFINITION_PATTERN = re.compile(
        r'"([A-Z][^"]+)"\s+(?:means?|shall\s+mean|refers?\s+to|has\s+the\s+meaning)',
        re.IGNORECASE
    )

    # Structure patterns for document hierarchy
    ARTICLE_HEADER_PATTERN = re.compile(
        r'^(?:ARTICLE|Article)\s+([IVXLCDM]+|\d+)(?:\s*[:\.\-]\s*|\s+)(.+?)(?:\n|$)',
        re.MULTILINE
    )
    SECTION_HEADER_PATTERN = re.compile(
        r'^(?:Section|SECTION|Sec\.?)\s*(\d+(?:\.\d+)*)(?:\s*[:\.\-]\s*|\s+)(.+?)(?:\n|$)',
        re.MULTILINE
    )

    def extract_citations(self, text: str, chunk_start: int = 0) -> List[ExtractedCitation]:
        """Extract all citations from text.

        Args:
            text: The text to extract citations from
            chunk_start: Offset to add to character positions

        Returns:
            List of extracted citations
        """
        citations = []

        # Internal references
        citations.extend(self._extract_pattern(
            text, self.SECTION_PATTERN, CitationType.INTERNAL,
            "Section", chunk_start
        ))
        citations.extend(self._extract_pattern(
            text, self.ARTICLE_PATTERN, CitationType.INTERNAL,
            "Article", chunk_start
        ))
        citations.extend(self._extract_pattern(
            text, self.EXHIBIT_PATTERN, CitationType.EXHIBIT,
            "Exhibit", chunk_start
        ))
        citations.extend(self._extract_pattern(
            text, self.CLAUSE_PATTERN, CitationType.CONTRACT_CLAUSE,
            "Clause", chunk_start
        ))

        # Statutes
        citations.extend(self._extract_usc(text, chunk_start))
        citations.extend(self._extract_cfr(text, chunk_start))
        citations.extend(self._extract_pattern(
            text, self.UCC_PATTERN, CitationType.STATUTE,
            "UCC", chunk_start
        ))

        # Case law
        citations.extend(self._extract_cases(text, chunk_start))

        # Definitions
        citations.extend(self._extract_definitions(text, chunk_start))

        return citations

    def _extract_pattern(
        self,
        text: str,
        pattern: re.Pattern,
        citation_type: CitationType,
        prefix: str,
        chunk_start: int
    ) -> List[ExtractedCitation]:
        """Extract citations matching a pattern."""
        citations = []
        for match in pattern.finditer(text):
            citations.append(ExtractedCitation(
                citation_type=citation_type,
                text=match.group(0),
                normalized=f"{prefix} {match.group(1)}".strip(),
                start_char=chunk_start + match.start(),
                end_char=chunk_start + match.end(),
                context=text[max(0, match.start()-50):match.end()+50]
            ))
        return citations

    def _extract_usc(self, text: str, chunk_start: int) -> List[ExtractedCitation]:
        """Extract U.S. Code citations."""
        citations = []
        for match in self.USC_PATTERN.finditer(text):
            citations.append(ExtractedCitation(
                citation_type=CitationType.STATUTE,
                text=match.group(0),
                normalized=f"{match.group(1)} U.S.C. § {match.group(2)}",
                start_char=chunk_start + match.start(),
                end_char=chunk_start + match.end(),
                context=text[max(0, match.start()-50):match.end()+50]
            ))
        return citations

    def _extract_cfr(self, text: str, chunk_start: int) -> List[ExtractedCitation]:
        """Extract Code of Federal Regulations citations."""
        citations = []
        for match in self.CFR_PATTERN.finditer(text):
            citations.append(ExtractedCitation(
                citation_type=CitationType.REGULATION,
                text=match.group(0),
                normalized=f"{match.group(1)} C.F.R. § {match.group(2)}",
                start_char=chunk_start + match.start(),
                end_char=chunk_start + match.end(),
                context=text[max(0, match.start()-50):match.end()+50]
            ))
        return citations

    def _extract_cases(self, text: str, chunk_start: int) -> List[ExtractedCitation]:
        """Extract case citations."""
        citations = []
        # Look for "X v. Y" pattern with nearby reporter citation
        for match in self.CASE_PATTERN.finditer(text):
            # Check if there's a reporter citation nearby
            surrounding = text[match.start():min(len(text), match.end()+50)]
            reporter_match = self.CASE_REPORTER_PATTERN.search(surrounding)

            if reporter_match:
                full_text = text[match.start():match.end() + reporter_match.end()]
                citations.append(ExtractedCitation(
                    citation_type=CitationType.CASE_LAW,
                    text=full_text,
                    normalized=f"{match.group(1)} v. {match.group(2)}",
                    start_char=chunk_start + match.start(),
                    end_char=chunk_start + match.end() + reporter_match.end(),
                    context=text[max(0, match.start()-30):match.end()+80]
                ))
        return citations

    def _extract_definitions(self, text: str, chunk_start: int) -> List[ExtractedCitation]:
        """Extract defined terms."""
        citations = []
        for match in self.DEFINITION_PATTERN.finditer(text):
            citations.append(ExtractedCitation(
                citation_type=CitationType.DEFINITION,
                text=match.group(0),
                normalized=match.group(1),
                start_char=chunk_start + match.start(),
                end_char=chunk_start + match.end(),
                context=text[max(0, match.start()-20):match.end()+100]
            ))
        return citations

    def extract_structure(self, text: str) -> List[StructureNode]:
        """Extract document structure hierarchy.

        Args:
            text: Full document text

        Returns:
            List of top-level structure nodes with children
        """
        nodes = []

        # Find all articles
        for match in self.ARTICLE_HEADER_PATTERN.finditer(text):
            node = StructureNode(
                level=1,
                label=f"Article {match.group(1)}",
                title=match.group(2).strip(),
                start_char=match.start(),
                end_char=match.end(),
            )
            nodes.append(node)

        # Find all sections
        for match in self.SECTION_HEADER_PATTERN.finditer(text):
            node = StructureNode(
                level=2,
                label=f"Section {match.group(1)}",
                title=match.group(2).strip(),
                start_char=match.start(),
                end_char=match.end(),
            )
            nodes.append(node)

        # Sort by position
        nodes.sort(key=lambda n: n.start_char)

        # Build hierarchy (assign sections to articles)
        root_nodes = []
        current_article = None

        for node in nodes:
            if node.level == 1:  # Article
                current_article = node
                root_nodes.append(node)
            elif node.level == 2:  # Section
                if current_article:
                    current_article.children.append(node)
                else:
                    root_nodes.append(node)

        return root_nodes


def extract_citations_from_chunk(
    content: str,
    start_char: int = 0,
) -> List[Dict]:
    """Convenience function to extract citations from a chunk.

    Returns list of dicts suitable for database insertion.
    """
    extractor = CitationExtractor()
    citations = extractor.extract_citations(content, start_char)

    return [
        {
            "citation_type": c.citation_type.value,
            "citation_text": c.text,
            "normalized_citation": c.normalized,
            "start_char": c.start_char,
            "end_char": c.end_char,
            "context": c.context,
        }
        for c in citations
    ]
