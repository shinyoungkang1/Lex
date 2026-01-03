"""
Reranker module for document reranking.

Supports:
1. Vertex AI Ranking API - Fast cloud-based semantic reranker (recommended)
2. mxbai-rerank (mixedbread-ai/mxbai-rerank-large-v2) - Best open source, 57.49 BEIR
3. Sentence Transformers CrossEncoder - Alternative cross-encoder
4. Gemini LLM fallback - When no cross-encoder is available
"""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


# ============================================================================
# LLM Reranker Schema and Prompts
# ============================================================================

class RerankerOutput(BaseModel):
    """LLM reranker output - maps passage IDs to relevance scores."""

    scores: Dict[str, int] = Field(
        default_factory=dict,
        description="Mapping of passage ID to relevance score (5-10)",
    )

    @field_validator("scores")
    @classmethod
    def validate_scores(cls, v: Dict[str, int]) -> Dict[str, int]:
        """Filter to only valid scores (5-10) and valid key format."""
        return {
            k: s for k, s in v.items()
            if k.startswith("id") and isinstance(s, int) and 5 <= s <= 10
        }


RERANKER_SYSTEM_PROMPT = """You are a legal document relevance evaluator for a RAG system.

Task: Score how well each passage answers the given query.

Grading Scale:
10: EXACT ANSWER - Contains the specific clause, number, or definition that directly answers the query
9: NEAR-EXACT - Contains the answer with minimal inference needed
8: STRONG - Directly relevant clause addressing the query's core intent
7: GOOD - Substantial relevant info but missing one key element
6: PARTIAL - Right topic but lacks specifics for complete answer
5: LIMITED - Related concept but indirect connection
4-0: Not relevant (exclude from output)

Rules:
- Return ONLY valid JSON, no spaces
- Scores must be integers 5-10
- EXCLUDE passages scoring below 5
- Return {} if no passages score 5+
- No explanations, just the JSON"""

RERANKER_USER_PROMPT = """Query: {query}

Passages:
{passages}

Return relevance scores as JSON: {{"id0":score,"id1":score,...}}"""


@dataclass
class RerankResult:
    """Result of reranking operation."""
    original_index: int
    score: float
    content: str


class BaseReranker(ABC):
    """Abstract base class for rerankers."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: int = 5,
    ) -> List[RerankResult]:
        """Rerank documents by relevance to query.

        Args:
            query: The search query
            documents: List of document texts to rerank
            top_k: Number of top results to return

        Returns:
            List of RerankResult sorted by relevance (highest first)
        """
        pass


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder reranker using sentence-transformers or mxbai."""

    def __init__(
        self,
        model_name: str = "mixedbread-ai/mxbai-rerank-large-v2",
        device: str = "cpu",
    ):
        """Initialize cross-encoder reranker.

        Args:
            model_name: HuggingFace model name
            device: Device to run on ("cpu", "cuda", "mps")
        """
        self.model_name = model_name
        self.device = device
        self._model = None
        self._model_type = None

    def _load_model(self):
        """Lazy load the model."""
        if self._model is not None:
            return

        # Try mxbai-rerank first
        try:
            from mxbai_rerank import MxbaiRerankV2
            self._model = MxbaiRerankV2(self.model_name, device=self.device)
            self._model_type = "mxbai"
            logger.info(f"Loaded mxbai reranker: {self.model_name}")
            return
        except ImportError:
            pass

        # Try sentence-transformers CrossEncoder
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, device=self.device)
            self._model_type = "sentence_transformers"
            logger.info(f"Loaded sentence-transformers CrossEncoder: {self.model_name}")
            return
        except ImportError:
            pass

        raise ImportError(
            "No cross-encoder library available. Install one of:\n"
            "  pip install mxbai-rerank\n"
            "  pip install sentence-transformers"
        )

    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: int = 5,
    ) -> List[RerankResult]:
        """Rerank using cross-encoder."""
        if not documents:
            return []

        self._load_model()

        if self._model_type == "mxbai":
            # mxbai-rerank API
            results = self._model.rank(query, documents)
            sorted_results = sorted(results, key=lambda x: x["score"], reverse=True)
            return [
                RerankResult(
                    original_index=r["index"],
                    score=r["score"],
                    content=documents[r["index"]],
                )
                for r in sorted_results[:top_k]
            ]
        else:
            # sentence-transformers CrossEncoder API
            pairs = [(query, doc) for doc in documents]
            scores = self._model.predict(pairs)

            # Sort by score descending
            indexed_scores = list(enumerate(scores))
            indexed_scores.sort(key=lambda x: x[1], reverse=True)

            return [
                RerankResult(
                    original_index=idx,
                    score=float(score),
                    content=documents[idx],
                )
                for idx, score in indexed_scores[:top_k]
            ]


class GeminiReranker(BaseReranker):
    """LLM-based reranker using Gemini with JSON output.

    Uses a legal-domain specific prompt with grading rubric (5-10 scale)
    and Pydantic validation for score filtering.
    """

    def __init__(self, gemini_client, max_chunk_chars: int = None):
        """Initialize Gemini reranker.

        Args:
            gemini_client: GeminiClient instance
            max_chunk_chars: Maximum characters per passage (None = no limit)
        """
        self.gemini = gemini_client
        self.max_chunk_chars = max_chunk_chars  # None means no truncation

    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: int = 5,
    ) -> List[RerankResult]:
        """Rerank documents using LLM with forced JSON output.

        Uses Gemini's response_mime_type="application/json" to force valid JSON
        without needing a schema (Dict types aren't supported in Gemini schemas).

        Scores each passage on a 5-10 scale based on relevance to the query.
        Passages scoring below 5 are excluded from results.

        Args:
            query: The search query
            documents: List of document texts to rerank
            top_k: Number of top results to return

        Returns:
            List of RerankResult sorted by relevance (highest first)
        """
        if not documents:
            return []

        # Format passages with XML tags and IDs for reliable parsing
        # No truncation - modern LLMs have large context windows
        passages = "\n".join(
            f"<passage id='id{i}'>{doc if self.max_chunk_chars is None else doc[:self.max_chunk_chars]}</passage>"
            for i, doc in enumerate(documents)
        )

        user_prompt = RERANKER_USER_PROMPT.format(
            query=query,
            passages=passages
        )

        try:
            # Use analyze_json to force application/json output
            response_text = await self.gemini.analyze_json(
                content=user_prompt,
                instructions=RERANKER_SYSTEM_PROMPT,
            )

            # Parse JSON response (already valid JSON due to mime type)
            scores_dict = json.loads(response_text)

            # Validate and filter scores using the Pydantic model
            validated = RerankerOutput(scores=scores_dict)

            # Convert to RerankResult, sorted by score descending
            results = []
            for key, score in validated.scores.items():
                try:
                    idx = int(key.replace("id", ""))
                    if idx < len(documents):
                        results.append(RerankResult(
                            original_index=idx,
                            score=float(score),
                            content=documents[idx],
                        ))
                except (ValueError, IndexError):
                    continue

            # Sort by score descending and limit to top_k
            results.sort(key=lambda x: -x.score)
            return results[:top_k]

        except Exception as e:
            logger.warning(f"Gemini LLM reranking failed: {e}")
            # Fallback: return documents in original order with decreasing scores
            return [
                RerankResult(
                    original_index=i,
                    score=10.0 - (i * 0.1),  # Start at 10, decrease slightly
                    content=doc,
                )
                for i, doc in enumerate(documents[:top_k])
            ]


class VertexAIReranker(BaseReranker):
    """Vertex AI Ranking API reranker - fast cloud-based semantic reranker."""

    def __init__(
        self,
        project_id: str,
        location: str = "global",
        model: str = "semantic-ranker-default-004",
    ):
        """Initialize Vertex AI reranker.

        Args:
            project_id: Google Cloud project ID
            location: API location (default: "global")
            model: Ranking model to use
        """
        self.project_id = project_id
        self.location = location
        self.model = model
        self._client = None

    def _get_client(self):
        """Lazy load the Discovery Engine client."""
        if self._client is None:
            from google.cloud import discoveryengine_v1 as discoveryengine
            self._client = discoveryengine.RankServiceClient()
        return self._client

    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: int = 5,
    ) -> List[RerankResult]:
        """Rerank using Vertex AI Ranking API."""
        if not documents:
            return []

        try:
            from google.cloud import discoveryengine_v1 as discoveryengine

            client = self._get_client()

            # Build ranking config path
            ranking_config = client.ranking_config_path(
                project=self.project_id,
                location=self.location,
                ranking_config="default_ranking_config",
            )

            # Build records (max 200, no truncation - modern models handle long content)
            records = []
            for i, doc in enumerate(documents[:200]):
                records.append(
                    discoveryengine.RankingRecord(
                        id=str(i),
                        content=doc,  # Full content, no truncation
                    )
                )

            # Make ranking request
            request = discoveryengine.RankRequest(
                ranking_config=ranking_config,
                model=self.model,
                top_n=min(top_k, len(documents)),
                query=query,
                records=records,
            )

            response = client.rank(request=request)

            # Convert response to RerankResult list
            results = []
            for record in response.records:
                idx = int(record.id)
                results.append(
                    RerankResult(
                        original_index=idx,
                        score=record.score,
                        content=documents[idx],
                    )
                )

            return results

        except Exception as e:
            logger.error(f"Vertex AI ranking failed: {e}")
            raise


class HybridReranker(BaseReranker):
    """Hybrid reranker that tries cross-encoder first, falls back to Gemini."""

    def __init__(
        self,
        gemini_client,
        cross_encoder_model: str = "mixedbread-ai/mxbai-rerank-large-v2",
        device: str = "cpu",
    ):
        """Initialize hybrid reranker.

        Pre-loads cross-encoder model at startup for faster first query.

        Args:
            gemini_client: GeminiClient for fallback
            cross_encoder_model: Cross-encoder model name
            device: Device for cross-encoder
        """
        self.gemini_reranker = GeminiReranker(gemini_client)
        self.cross_encoder_model = cross_encoder_model
        self.device = device

        # Pre-load cross-encoder at startup (not lazy)
        try:
            self._cross_encoder = CrossEncoderReranker(
                model_name=cross_encoder_model,
                device=device,
            )
            self._cross_encoder._load_model()
            self._cross_encoder_available = True
            logger.info(f"Cross-encoder preloaded successfully on {device}")
        except Exception as e:
            logger.warning(f"Cross-encoder preload failed, using Gemini fallback: {e}")
            self._cross_encoder = None
            self._cross_encoder_available = False

    def _check_cross_encoder(self) -> bool:
        """Check if cross-encoder is available (already loaded at init)."""
        return self._cross_encoder_available

    async def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: int = 5,
    ) -> List[RerankResult]:
        """Rerank using cross-encoder if available, else Gemini."""
        if self._check_cross_encoder():
            return await self._cross_encoder.rerank(query, documents, top_k)
        else:
            return await self.gemini_reranker.rerank(query, documents, top_k)


def create_reranker(
    gemini_client=None,
    reranker_type: str = "vertex_ai",
    cross_encoder_model: str = "mixedbread-ai/mxbai-rerank-large-v2",
    device: str = "cpu",
    vertex_project_id: str = None,
    vertex_location: str = "global",
    vertex_model: str = "semantic-ranker-default-004",
) -> BaseReranker:
    """Factory function to create appropriate reranker.

    Args:
        gemini_client: GeminiClient for LLM-based reranking (optional for vertex_ai)
        reranker_type: Type of reranker ("vertex_ai", "cross_encoder", "gemini")
        cross_encoder_model: Model name for cross-encoder
        device: Device for cross-encoder
        vertex_project_id: Google Cloud project ID (required for vertex_ai)
        vertex_location: Vertex AI location
        vertex_model: Vertex AI ranking model

    Returns:
        Appropriate reranker instance
    """
    if reranker_type == "vertex_ai":
        if not vertex_project_id:
            import os
            vertex_project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
            if not vertex_project_id:
                # Try getting from gcloud config
                try:
                    import google.auth
                    _, project = google.auth.default()
                    vertex_project_id = project
                except Exception:
                    pass
            if not vertex_project_id:
                raise ValueError(
                    "vertex_project_id required for Vertex AI reranker. "
                    "Set GOOGLE_CLOUD_PROJECT env var or pass vertex_project_id."
                )
        return VertexAIReranker(
            project_id=vertex_project_id,
            location=vertex_location,
            model=vertex_model,
        )
    elif reranker_type == "cross_encoder":
        return HybridReranker(
            gemini_client=gemini_client,
            cross_encoder_model=cross_encoder_model,
            device=device,
        )
    else:  # gemini
        if not gemini_client:
            raise ValueError("gemini_client required for Gemini reranker")
        return GeminiReranker(gemini_client)
