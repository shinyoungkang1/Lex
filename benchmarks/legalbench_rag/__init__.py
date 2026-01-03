"""
LegalBench-RAG Evaluation Harness

Evaluates Lex RAG pipeline against the LegalBench-RAG benchmark.
Target: Beat their 69.6% retrieval baseline.

Usage:
    python -m benchmarks.legalbench_rag.setup      # Download data
    python -m benchmarks.legalbench_rag.loader     # Index corpus
    python -m benchmarks.legalbench_rag.evaluate   # Run evaluation
"""

__version__ = "0.1.0"
