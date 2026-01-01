"""
Entity Extraction Service - Automated extraction of structured legal entities from documents.
"""

from app.services.extraction.extractor import EntityExtractor
from app.services.extraction.prompts import EXTRACTION_PROMPTS

__all__ = ["EntityExtractor", "EXTRACTION_PROMPTS"]
