# DOCUMENT MANAGEMNET SYSTEM RAG

A modular vector + knowledge-graph multimodal RAG system built on RAG-Anything and LightRAG.

## Project Structure

```text
.
├── data/
│   ├── raw/                        # Source documents (PDFs, text, multimodal files)
│   └── processed/                  # Cleaned chunks and extracted entity/triple JSONs
├── eval/
│   ├── datasets/                   # Test Q&A pairs (including multi-hop graph queries)
│   └── evaluate.py                 # Retrieval & answer accuracy benchmarks
├── src/
│   ├── ingestion/
│   │   ├── loader.py               # Parse raw documents (MinerU, Docling, PaddleOCR, OMML, batch)
│   │   └── chunker.py              # Split text & multimodal content with shared chunk_ids
│   ├── indexing/
│   │   ├── vector_indexer.py       # Embed chunks and upsert to vector storage
│   │   ├── graph_extractor.py      # Extract multimodal entities & relationships via LLM/VLM
│   │   └── graph_indexer.py        # Build nodes & edges in knowledge graph storage
│   ├── retrieval/
│   │   ├── vector_search.py        # Semantic similarity search
│   │   ├── graph_search.py         # Cypher / multi-hop neighborhood traversal
│   │   └── hybrid_fusion.py        # Merge, deduplicate, and rerank vector + graph context
│   ├── generation/
│   │   ├── prompts.py              # Prompts formatted for text chunks & graph triples
│   │   └── llm_client.py           # Cloud or local LLM (Ollama / OpenAI) wrapper & resilience
│   ├── api/
│   │   └── app.py                  # FastAPI backend endpoints (/health, /ingest, /query) & CLI
│   └── utils/
│       └── config.py               # Load config.yaml and .env variables
├── tests/                          # Unit & integration test suite
├── .env.example                    # DB URIs (Neo4j, Chroma), model hosts, API keys
├── config.yaml                     # Chunk size, top_k, graph traversal depth, model names
├── requirements.txt
└── README.md
```

## Quick Start

1. **Configure environment and settings**
   ```bash
   cp .env.example .env
   # Edit .env with your Ollama / OpenAI / Neo4j credentials
   # Tune chunking, retrieval, and model defaults in config.yaml
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ingest & Query via CLI**
   ```bash
   python -m src.api.app --input data/raw/RAG-Anything_Technical_Guide.pdf --query "What parsers are supported?" --mode hybrid
   ```

4. **Launch FastAPI Backend or LightRAG WebUI**
   ```bash
   # FastAPI endpoints (/health, /ingest, /query)
   python -m src.api.app --api --port 8000

   # LightRAG API & WebUI console
   python -m src.api.app --server --port 9621
   ```

5. **Run Evaluation & Tests**
   ```bash
   python eval/evaluate.py --qa-data-dir eval/datasets --output-dir eval/results
   pytest -q
   ```
