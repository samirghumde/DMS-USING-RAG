# 🚀 DMS USING RAG : All-in-One Multimodal Document Management System

<div align="center">
  <div style="width: 100%; height: 2px; margin: 20px 0; background: linear-gradient(90deg, transparent, #00d9ff, transparent);"></div>
</div>

<div align="center">
  <a href="#-quick-start--installation" style="text-decoration: none;">
    <img src="https://img.shields.io/badge/Quick%20Start-Get%20Started%20Now-00d9ff?style=for-the-badge&logo=rocket&logoColor=white&labelColor=1a1a2e" alt="Quick Start">
  </a>
  <a href="https://github.com/samirghumde/DMS-USING-RAG" style="text-decoration: none;">
    <img src="https://img.shields.io/badge/Repository-DMS%20USING%20RAG-1a1a2e?style=for-the-badge&logo=github&logoColor=white" alt="DMS USING RAG Repository">
  </a>
</div>

---

## 🌟 System Overview

*Next-Generation Multimodal Vector + Knowledge Graph Document Intelligence*

<div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%); border-radius: 15px; padding: 25px; margin: 20px 0; border: 2px solid #00d9ff; box-shadow: 0 0 30px rgba(0, 217, 255, 0.3);">

Modern documents increasingly contain diverse multimodal content—text, images, tables, equations, charts, audio, and video—that traditional text-only retrieval systems cannot effectively process. **DMS USING RAG** addresses this challenge as a comprehensive **All-in-One Multimodal Document Management System** powered by **vector search and knowledge-graph indexing**.

As a unified solution, **DMS USING RAG** **eliminates the need for multiple specialized tools**. It provides **seamless ingestion, chunking, graph extraction, and querying across all content modalities** within a single integrated architecture with a FastAPI backend and interactive WebUI console.

Users can upload and query documents containing **interleaved text**, **visual diagrams**, **structured tables**, and **mathematical formulations** through **one cohesive interface**. This consolidated approach makes **DMS USING RAG** ideal for academic research, technical documentation, financial reports, and enterprise knowledge management.

</div>

### 🎯 Key Features

<div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); border-radius: 15px; padding: 25px; margin: 20px 0;">

- **🔄 End-to-End Multimodal Pipeline** - Complete workflow from document upload and parsing to chunk indexing, knowledge graph construction, and intelligent query answering
- **📄 Universal Document Support** - Seamless processing of PDFs, Office documents, images, text/Markdown, audio, and video files
- **🧠 Specialized Content Analysis** - Dedicated processors (`ImageModalProcessor`, `TableModalProcessor`, `EquationModalProcessor`, `AudioModalProcessor`, `VideoModalProcessor`, `GenericModalProcessor`)
- **🔗 Multimodal Knowledge Graph** - Automatic entity extraction and cross-modal relationship discovery stored alongside vector embeddings
- **⚡ Adaptive Parsing Modes** - Flexible MinerU, Docling, and PaddleOCR parsing (including MinerU 3.x `content_list_v2.json`), plus direct pre-parsed content list insertion
- **🎯 Vector + Knowledge Graph Retrieval** - Combines semantic vector similarity, graph neighborhood traversal, deduplication, and reranking (`hybrid`, `local`, `global`, `naive`, `mix` modes)
- **🖥️ Built-in WebUI & FastAPI Server** - Ready-to-use Document Management Console (`/webui/`), Workspace UI (`/workspace/`), Swagger API Docs (`/docs`), and REST endpoints (`/health`, `/ingest`, `/query`)

</div>

---

## 📂 Project Structure

```text
.
├── data/
│   ├── raw/                        # Source documents (PDFs, text, multimodal files)
│   └── processed/                  # Cleaned chunks, vector indexes, graph & KV JSONs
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
├── .env.example                    # DB URIs (Neo4j, ChromaDB), model hosts, API keys
├── config.yaml                     # Chunk size, top_k, graph traversal depth, model names
├── requirements.txt
└── README.md
```

---

## 🏗️ Algorithm & Architecture

<div style="background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 100%); border-radius: 15px; padding: 25px; margin: 20px 0; border-left: 5px solid #00d9ff;">

### Core Pipeline

**DMS USING RAG** implements a **multi-stage multimodal pipeline** combining vector embeddings and knowledge-graph reasoning for high-accuracy document ingestion and retrieval.

</div>

<div align="center">
  <div style="width: 100%; max-width: 680px; margin: 20px auto; padding: 20px; background: linear-gradient(135deg, rgba(0, 217, 255, 0.1) 0%, rgba(0, 217, 255, 0.05) 100%); border-radius: 15px; border: 1px solid rgba(0, 217, 255, 0.2);">
    <div style="display: flex; justify-content: space-around; align-items: center; flex-wrap: wrap; gap: 20px;">
      <div style="text-align: center;">
        <div style="font-size: 24px; margin-bottom: 10px;">📄</div>
        <div style="font-size: 14px; color: #00d9ff;">1. Document Parsing</div>
      </div>
      <div style="font-size: 20px; color: #00d9ff;">→</div>
      <div style="text-align: center;">
        <div style="font-size: 24px; margin-bottom: 10px;">🧠</div>
        <div style="font-size: 14px; color: #00d9ff;">2. Multimodal Analysis</div>
      </div>
      <div style="font-size: 20px; color: #00d9ff;">→</div>
      <div style="text-align: center;">
        <div style="font-size: 24px; margin-bottom: 10px;">🔍</div>
        <div style="font-size: 14px; color: #00d9ff;">3. Vector + Graph Index</div>
      </div>
      <div style="font-size: 20px; color: #00d9ff;">→</div>
      <div style="text-align: center;">
        <div style="font-size: 24px; margin-bottom: 10px;">🎯</div>
        <div style="font-size: 14px; color: #00d9ff;">4. Fusion Retrieval</div>
      </div>
    </div>
  </div>
</div>

### 1. Document Parsing (`src/ingestion/loader.py`)

<div style="background: linear-gradient(90deg, #1a1a2e 0%, #16213e 100%); border-radius: 10px; padding: 20px; margin: 15px 0; border-left: 4px solid #4ecdc4;">

- **⚙️ Multi-Parser Support**: Integrates [MinerU](https://github.com/opendatalab/MinerU), Docling, and PaddleOCR (with OMML equation extraction for Office documents) for high-fidelity document structure extraction.
- **🧩 Adaptive Content Decomposition**: Segments documents into coherent text blocks, images, structured tables, equations, and custom blocks while preserving page indices, bounding boxes, and captions.
- **📁 Universal Format Support**: Handles PDFs, Office files (`DOC/DOCX/PPT/PPTX/XLS/XLSX`), images, Markdown/text, audio, and video.

</div>

### 2. Chunking & Multimodal Understanding (`src/ingestion/chunker.py`, `src/indexing/graph_extractor.py`)

<div style="background: linear-gradient(90deg, #16213e 0%, #0f3460 100%); border-radius: 10px; padding: 20px; margin: 15px 0; border-left: 4px solid #ff6b6b;">

- **🎯 Autonomous Content Routing**: Automatically routes text, visual, tabular, mathematical, audio, and video elements through dedicated processors.
- **🔍 Visual Content Analyzer**: Uses a vision-language model (VLM) to generate context-aware image descriptions and spatial relationships.
- **📊 Structured Data Interpreter**: Extracts tabular structure, captions, footnotes, and statistical summaries.
- **📐 Mathematical Expression Parser**: Parses LaTeX formulas and links them to surrounding domain context.
- **🔧 Extensible Modality Handler**: Supports custom processors via `GenericModalProcessor`.

</div>

### 3. Vector & Knowledge Graph Indexing (`src/indexing/vector_indexer.py`, `src/indexing/graph_indexer.py`)

<div style="background: linear-gradient(90deg, #0f3460 0%, #1a1a2e 100%); border-radius: 10px; padding: 20px; margin: 15px 0; border-left: 4px solid #00d9ff;">

- **📌 Shared Chunk IDs & Vector Embeddings**: Embeds chunks (e.g., via Ollama `bge-m3:latest` or OpenAI embeddings) and stores vectors in local NanoVectorDB storage (or external ChromaDB).
- **🔗 Cross-Modal Entity & Relation Extraction**: Extracts entities and relationships into a NetworkX knowledge graph (or external Neo4j) with `"belongs_to"` hierarchical links preserved across text and multimodal blocks.

</div>

### 4. Vector + Graph Fusion Retrieval (`src/retrieval/vector_search.py`, `graph_search.py`, `hybrid_fusion.py`)

<div style="background: linear-gradient(90deg, #1a1a2e 0%, #16213e 100%); border-radius: 10px; padding: 20px; margin: 15px 0; border-left: 4px solid #4ecdc4;">

- **🔀 Multi-Mode Search**: Supports `hybrid`, `local`, `global`, `naive`, and `mix` query modes.
- **⚖️ Deduplication & Reranking**: Merges semantic vector chunks with multi-hop graph neighborhood context via `deduplicate_and_rerank_context`.
- **🖼️ VLM-Enhanced Querying**: Automatically feeds retrieved image references into the configured VLM when visual context is relevant.

</div>

---

## 🚀 Quick Start & Installation

*Set Up and Run DMS USING RAG*

### Prerequisites

- **Python** `3.10+` (recommended `3.11`–`3.13`)
- **Ollama** (for local LLM & embeddings, e.g., `qwen2.5:3b` and `bge-m3:latest`) **or** an **OpenAI-compatible API key**
- **LibreOffice** *(only required if parsing Office files: `.doc`, `.docx`, `.ppt`, `.pptx`, `.xls`, `.xlsx`)*:
  - **macOS**: `brew install --cask libreoffice`
  - **Ubuntu / Debian**: `sudo apt-get install libreoffice`
  - **CentOS / RHEL**: `sudo yum install libreoffice`
  - **Windows**: Download from [libreoffice.org](https://www.libreoffice.org/download/download/)

### Step 1: Clone the Repository

```bash
git clone https://github.com/samirghumde/DMS-USING-RAG.git
cd DMS-USING-RAG
```

### Step 2: Create a Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

#### Optional Multimodal Extensions

Uncomment or install any optional dependencies listed in `requirements.txt` as needed:

```bash
# Extended image formats (BMP, TIFF, GIF, WebP)
pip install "Pillow>=10.0.0"

# Text / Markdown to PDF rendering
pip install "reportlab>=4.0.0" "markdown>=3.4.0" "weasyprint>=60.0" "pygments>=2.10.0"

# Scanned PDF OCR support
pip install "paddleocr>=2.7.0" "pypdfium2>=4.25.0"

# Audio & Video multimodal processing (also requires ffmpeg on PATH)
pip install "faster-whisper>=1.0.0" "scenedetect[opencv]>=0.6.0" "moviepy>=2.0.0" "opencv-python>=4.8.0"
```

Verify MinerU parser installation:

```bash
mineru --version
```

### Step 3: Pull Local Models (If Using Ollama)

```bash
ollama serve
ollama pull qwen2.5:3b
ollama pull bge-m3:latest
```

### Step 4: Configure `.env` and `config.yaml`

```bash
cp .env.example .env
```

Edit `.env` and `config.yaml` to match your setup (local Ollama vs. OpenAI, storage paths, chunk sizes, or optional Neo4j / ChromaDB credentials).

Key `.env` variables:

```bash
HOST=0.0.0.0
PORT=9621
WEBUI_TITLE='DMS USING RAG'
WEBUI_DESCRIPTION='Vector + Knowledge Graph Multimodal RAG System'

INPUT_DIR=./data/raw
WORKING_DIR=./data/processed
OUTPUT_DIR=./data/processed/output

PARSER=mineru                   # mineru | docling | paddleocr
PARSE_METHOD=auto               # auto | ocr | txt
CHUNK_SIZE=800
CHUNK_OVERLAP_SIZE=80
TOP_K=20
GRAPH_TRAVERSAL_DEPTH=2

LLM_BINDING=ollama              # ollama | openai
LLM_MODEL=qwen2.5:3b
VISION_MODEL=qwen2.5:3b
LLM_BINDING_HOST=http://localhost:11434

EMBEDDING_BINDING=ollama
EMBEDDING_MODEL=bge-m3:latest
EMBEDDING_DIM=1024
EMBEDDING_BINDING_HOST=http://localhost:11434
```

### Step 5: Run DMS USING RAG

#### Option A: Launch the DMS USING RAG Server & WebUI (Recommended)

```bash
python -m src.api.app --server --port 9621
```

Once running, open:
- **WebUI Console**: http://localhost:9621/webui/
- **Workspace UI**: http://localhost:9621/workspace/
- **API Swagger Docs**: http://localhost:9621/docs
- **Health Check**: http://localhost:9621/health

#### Option B: Launch the Lightweight FastAPI Service

```bash
python -m src.api.app --api --port 8000
```

Available REST endpoints:
- `GET /health` — Check active models, paths, and retrieval settings
- `POST /ingest` — Parse and index a document (`file_path`, `output_dir`, `parse_method`)
- `POST /query` — Query the knowledge base (`query`, `mode`, `top_k`)

#### Option C: Ingest & Query via CLI

```bash
python -m src.api.app \
  --input data/raw/sample.pdf \
  --query "What parsers are supported?" \
  --mode hybrid \
  --parser mineru
```

---

## 💻 Python SDK Usage Examples

### 1. End-to-End Document Processing & Querying

```python
import asyncio
from src.api.app import create_rag_engine

async def main():
    # Uses config.yaml and .env automatically
    rag = create_rag_engine(working_dir="./data/processed", parser="mineru")

    # Parse, chunk, extract knowledge graph, and index vectors
    await rag.process_document_complete(
        file_path="data/raw/sample.pdf",
        output_dir="./data/processed/output",
        parse_method="auto",
    )

    # Query the knowledge base (modes: hybrid, local, global, naive, mix)
    answer = await rag.aquery(
        "What are the main findings shown in the figures and tables?",
        mode="hybrid",
    )
    print("Query result:", answer)

    # Multimodal query with specific equation or table context
    multimodal_answer = await rag.aquery_with_multimodal(
        "Explain this formula and its relevance to the document content",
        multimodal_content=[{
            "type": "equation",
            "latex": "P(d|q) = \\frac{P(q|d) \\cdot P(d)}{P(q)}",
            "equation_caption": "Document relevance probability",
        }],
        mode="hybrid",
    )
    print("Multimodal query result:", multimodal_answer)

if __name__ == "__main__":
    asyncio.run(main())
```

### 2. Custom Configuration & Direct Content List Insertion

If you already have pre-parsed document blocks, insert them directly without re-running document parsing:

```python
import asyncio
from src import DMSUsingRAG, DMSUsingRAGConfig
from src.generation.llm_client import build_models
from src.utils.config import load_config

async def insert_content_list_example():
    settings = load_config()
    config = DMSUsingRAGConfig.from_yaml()
    llm_func, vision_func, emb_func = build_models(settings)

    rag = DMSUsingRAG(
        config=config,
        llm_model_func=llm_func,
        vision_model_func=vision_func,
        embedding_func=emb_func,
    )

    content_list = [
        {
            "type": "text",
            "text": "This is the introduction section of our technical document.",
            "page_idx": 0,
        },
        {
            "type": "image",
            "img_path": "/absolute/path/to/figure1.jpg",
            "image_caption": ["Figure 1: System Architecture"],
            "page_idx": 1,
        },
        {
            "type": "table",
            "table_body": "| Metric | Score |\n|---|---|\n| Accuracy | 95.2% |",
            "table_caption": ["Table 1: Evaluation Summary"],
            "page_idx": 2,
        },
        {
            "type": "equation",
            "latex": "P(d|q) = \\frac{P(q|d) \\cdot P(d)}{P(q)}",
            "text": "Document relevance probability formula",
            "page_idx": 3,
        },
    ]

    await rag.insert_content_list(
        content_list=content_list,
        file_path="research_paper.pdf",
        display_stats=True,
    )

    result = await rag.aquery(
        "Summarize the architecture and accuracy score.",
        mode="hybrid",
    )
    print(result)

if __name__ == "__main__":
    asyncio.run(insert_content_list_example())
```

### 3. Batch Folder Processing & Custom Modality Processors

```python
# Process an entire folder of documents concurrently
await rag.process_folder_complete(
    folder_path="./data/raw",
    output_dir="./data/processed/output",
    file_extensions=[".pdf", ".docx", ".pptx"],
    recursive=True,
    max_workers=4,
)
```

```python
from src.indexing.graph_extractor import GenericModalProcessor

class CustomModalProcessor(GenericModalProcessor):
    async def process_multimodal_content(self, modal_content, content_type, file_path, entity_name):
        enhanced_description = await self.analyze_custom_content(modal_content)
        entity_info = self.create_custom_entity(enhanced_description, entity_name)
        return await self._create_entity_and_chunk(enhanced_description, entity_info, file_path)
```

### 4. Re-processing Multimodal Content After a Storage Backend Change

If you migrate storage backends (for example, switching from local JSON/NanoVectorDB/NetworkX files to external Neo4j/ChromaDB), pass `force_multimodal_reprocess=True` to re-populate multimodal entities and relationships:

```python
await rag.process_document_complete(
    file_path="data/raw/sample.pdf",
    doc_id="doc-already-processed-id",
    force_multimodal_reprocess=True,
)
```

---

## 🧪 Supported Content Types & Parsers

### Document Formats

- **PDFs** — Research papers, reports, scanned documents, presentations
- **Office Documents** — `DOC`, `DOCX`, `PPT`, `PPTX`, `XLS`, `XLSX` (via LibreOffice)
- **Images** — `JPG`, `PNG`, `BMP`, `TIFF`, `GIF`, `WebP`
- **Text Files** — `TXT`, `MD` (including local Markdown image links `![alt](path)`)
- **Audio & Video** *(optional)* — `.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`, `.mp4`, `.mov`, `.webm`, `.avi`, `.mkv`

### Parser Backends

- **MinerU** (`parser="mineru"`) — High-accuracy PDF/image layout parsing, OCR, tables, formulas, and native MinerU 3.x `content_list_v2.json` support (automatically excluding repeated headers/footers unless `include_layout_blocks=True`)
- **Docling** (`parser="docling"`) — Optimized for Office documents and HTML structure preservation
- **PaddleOCR** (`parser="paddleocr"`) — OCR-focused parser for scanned PDFs and images

---

## 📊 Evaluation & Tests

Run the benchmark evaluation pipeline and full unit/integration test suite:

```bash
# Run Q&A benchmark evaluation
python eval/evaluate.py --qa-data-dir eval/datasets --output-dir eval/results

# Run all tests
pytest -q
```

---

## 🤝 Contribution

<div align="center" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; padding: 30px; margin: 30px 0;">
  <div style="margin-bottom: 20px;">
    <a href="https://github.com/samirghumde/DMS-USING-RAG" style="text-decoration: none;">
      <img src="https://img.shields.io/badge/⭐%20Star%20on%20GitHub-1a1a2e?style=for-the-badge&logo=github&logoColor=white" alt="Star on GitHub">
    </a>
    <a href="https://github.com/samirghumde/DMS-USING-RAG/issues" style="text-decoration: none;">
      <img src="https://img.shields.io/badge/🐛%20Report%20Issues-ff6b6b?style=for-the-badge&logo=github&logoColor=white" alt="Report Issues">
    </a>
    <a href="https://github.com/samirghumde/DMS-USING-RAG/discussions" style="text-decoration: none;">
      <img src="https://img.shields.io/badge/💬%20Discussions-4ecdc4?style=for-the-badge&logo=github&logoColor=white" alt="Discussions">
    </a>
  </div>
  <div style="color: #ffffff; font-size: 16px;">
    <b>DMS USING RAG</b> — Vector &amp; Knowledge Graph Multimodal Document Management System
  </div>
</div>
