# LegalBench-RAG Evaluation Harness

Evaluate the Lex RAG pipeline against the [LegalBench-RAG](https://github.com/zeroentropy-cc/legalbenchrag) benchmark.

## Target

Beat **69.6% retrieval** baseline (Recall@5).

## Quick Start

```bash
# 1. Download benchmark data
python -m benchmarks.legalbench_rag.setup

# 2. Index corpus into Lex database (~30-60 mins)
python -m benchmarks.legalbench_rag.loader

# 3. Run evaluation
python -m benchmarks.legalbench_rag.evaluate
```

## Benchmark Details

| Metric | Value |
|--------|-------|
| Queries | 6,858 |
| Corpus | 79M characters |
| Datasets | CUAD, ContractNLI, MAUD, PrivacyQA |
| Metric | Precision@k, Recall@k |

## Commands

### Setup

```bash
# Download benchmark data
python -m benchmarks.legalbench_rag.setup
```

### Load Corpus

```bash
# Index corpus into Lex
python -m benchmarks.legalbench_rag.loader

# Reset and reload
python -m benchmarks.legalbench_rag.loader --reset
```

### Evaluate

```bash
# Enterprise retriever (full pipeline)
python -m benchmarks.legalbench_rag.evaluate --retriever enterprise

# Basic retriever (KNN only)
python -m benchmarks.legalbench_rag.evaluate --retriever basic

# Ablation tests
python -m benchmarks.legalbench_rag.evaluate --no-hyde
python -m benchmarks.legalbench_rag.evaluate --no-rerank
python -m benchmarks.legalbench_rag.evaluate --no-hyde --no-rerank

# Compare all configurations
python -m benchmarks.legalbench_rag.evaluate --compare-all

# Limit queries for quick testing
python -m benchmarks.legalbench_rag.evaluate --limit 100
```

## Output

Results are saved to `benchmarks/legalbench_rag/results/`:

- `report_enterprise.json` - JSON metrics
- `report_enterprise.html` - Visual report
- `comparison.json` - Configuration comparison

## Metrics

| Metric | Description |
|--------|-------------|
| **Precision@k** | Fraction of top-k retrieved that match ground truth |
| **Recall@k** | Fraction of ground truth found in top-k |
| **Character overlap** | IoU at character level (exact position matching) |

## Retriever Configurations

| Config | Description |
|--------|-------------|
| `basic` | Simple pgvector KNN search |
| `enterprise` | Full pipeline: HyDE + Hybrid + RRF + Rerank |
| `enterprise --no-hyde` | Skip HyDE embedding |
| `enterprise --no-rerank` | Skip reranking step |

## Expected Output

```
LegalBench-RAG Evaluation Results
=================================
Retriever: enterprise (HyDE + RRF + Rerank)
Queries: 6,858
Corpus: 79M characters

┌─────────────────┬──────────┬──────────┐
│ K               │ Precision│ Recall   │
├─────────────────┼──────────┼──────────┤
│ @1              │    XX.X% │    XX.X% │
│ @5              │    XX.X% │    XX.X% │
│ @10             │    XX.X% │    XX.X% │
└─────────────────┴──────────┴──────────┘

✅ BEAT TARGET! 72.3% >= 69.6%
```

## Files

```
benchmarks/legalbench_rag/
├── __init__.py      # Package init
├── setup.py         # Download benchmark data
├── loader.py        # Index corpus into Lex
├── evaluate.py      # Run evaluation
├── metrics.py       # Precision/Recall calculations
├── report.py        # Generate reports
├── README.md        # This file
├── data/            # Benchmark data (git-ignored)
│   ├── corpus/      # Legal documents
│   ├── benchmarks/  # Query JSON files
│   └── file_mapping.json
└── results/         # Evaluation results
    ├── report_*.json
    ├── report_*.html
    └── comparison.json
```

## Troubleshooting

### "No corpus files found"

Run setup first:
```bash
python -m benchmarks.legalbench_rag.setup
```

### "Benchmark case not found"

Run loader first:
```bash
python -m benchmarks.legalbench_rag.loader
```

### Data download issues

The LegalBench-RAG dataset may need manual download. Check:
- https://github.com/zeroentropy-cc/legalbenchrag
- Look for Dropbox link in their README

## References

- [LegalBench-RAG Paper](https://arxiv.org/abs/2408.10343)
- [LegalBench-RAG GitHub](https://github.com/zeroentropy-cc/legalbenchrag)
- [LegalBench (Original)](https://github.com/HazyResearch/legalbench)
