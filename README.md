# RAG Quantization & Latency Benchmark

This repository contains reproducible benchmarking scripts for evaluating quantization degradation and retrieval latency in local RAG architectures.

## Files
- `retrieval.py`: Hybrid search mechanism combining BM25 lexical search and dense embeddings via Reciprocal Rank Fusion (RRF).
- `benchmark_eval.py`: Automated execution wrapper measuring generation throughput and response output.
- `eval_dataset.json`: Query-document test set.
- `requirements.txt`: Environment dependencies.

## Quickstart
```bash
pip install -r requirements.txt
python benchmark_eval.py

