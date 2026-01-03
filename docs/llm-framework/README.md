# LLM Framework

LLM clients and prompt assets used by the Agentic RAG stack.

---

## Overview

The LLM framework provides:
- **Gemini client integration** - reasoning, embeddings, and multimodal analysis
- **Agentic RAG loop** - iterative think/search/validate/synthesize workflow
- **Enterprise retrieval support** - hybrid search and reranking hooks
- **Extraction prompts** - structured outputs for document processing

---

## Providers

| Provider | Primary Use | Capabilities |
|----------|-------------|--------------|
| **Gemini** | Search, Embedding, Vision | Configurable embeddings (`EMBEDDING_DIMENSIONS`), multimodal analysis |
| **Claude** | Optional synthesis | Longer-form drafting (if enabled) |
| **Grok** | Optional review | Additional review passes (if enabled) |

---

## Documentation

| Document | Content |
|----------|---------|
| [Clients](./clients.md) | BaseLLMClient interface and provider implementations |
| [Prompts](./prompts.md) | EXTRACTION_PROMPTS reference |

---

## Configuration

Key settings in `app/config.py`:

| Setting | Description | Default |
|---------|-------------|---------|
| `GOOGLE_API_KEY` | Gemini API key | Required |
| `CLAUDE_API_KEY` | Anthropic API key (optional) | None |
| `GROK_API_KEY` | xAI API key (optional) | None |
| `GEMINI_MODEL` | Gemini model ID | gemini-3-flash-preview |
| `EMBEDDING_MODEL` | Embedding model | gemini-embedding-001 |
| `EMBEDDING_DIMENSIONS` | Vector dimensions | 3072 |
| `AGENTIC_RAG_MAX_ITERATIONS` | Agentic loop iterations | 5 |
| `AGENTIC_RAG_MIN_CONFIDENCE` | Early stop threshold | 0.7 |
| `AGENTIC_RAG_SEARCH_TOP_K` | Results per step | 10 |

---

## Related

- [RAG System](../rag/) - Document retrieval
- [Architecture](../architecture.md) - System overview
- [Schema](../schema/) - Database models
