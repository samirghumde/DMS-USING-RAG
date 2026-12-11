"""Tests for the organized hybrid RAG project architecture."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
import pytest

from src.api.app import app
from src.ingestion.chunker import build_shared_chunk_id, chunk_text_with_ids
from src.retrieval.graph_search import GraphSearch
from src.retrieval.hybrid_fusion import deduplicate_and_rerank_context
from src.retrieval.vector_search import VectorSearch
from src.utils.config import PROJECT_ROOT, DMSUsingRAGConfig, load_config


def test_load_config_reads_yaml_and_env_overrides(monkeypatch, tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "chunking:\n  chunk_size: 800\n  chunk_overlap: 50\nretrieval:\n  top_k: 5\n  graph_traversal_depth: 3\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CHUNK_SIZE", "1024")
    monkeypatch.delenv("CHUNK_OVERLAP_SIZE", raising=False)
    monkeypatch.setenv("TOP_K", "12")
    monkeypatch.delenv("GRAPH_TRAVERSAL_DEPTH", raising=False)

    cfg = load_config(config_path=cfg_file, env_path=tmp_path / "missing.env")
    assert cfg["chunking"]["chunk_size"] == 1024
    assert cfg["chunking"]["chunk_overlap"] == 50
    assert cfg["retrieval"]["top_k"] == 12
    assert cfg["retrieval"]["graph_traversal_depth"] == 3


def test_dms_using_rag_config_from_yaml(monkeypatch, tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "paths:\n  processed_dir: './custom_proc'\ningestion:\n  parser: 'docling'\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("WORKING_DIR", raising=False)
    monkeypatch.delenv("PARSER", raising=False)

    rag_cfg = DMSUsingRAGConfig.from_yaml(
        config_path=cfg_file, env_path=tmp_path / "missing.env"
    )
    assert rag_cfg.working_dir == "./custom_proc"
    assert rag_cfg.parser == "docling"


def test_chunk_text_with_shared_ids():
    text = "A" * 150
    chunks = chunk_text_with_ids(text, doc_id="doc-1", chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == build_shared_chunk_id("doc-1", 0, chunks[0]["text"])
    assert chunks[1]["chunk_index"] == 1
    assert len(chunks[0]["text"]) == 100
    assert len(chunks[1]["text"]) == 70


@pytest.mark.asyncio
async def test_vector_and_graph_search_and_fusion():
    class FakeLightRAG:
        aquery = AsyncMock(return_value="context-result")

    lr = FakeLightRAG()
    vs = VectorSearch(lr, default_top_k=7)
    gs = GraphSearch(lr, default_top_k=6, max_hops=2)

    assert await vs.search("hello") == "context-result"
    assert await gs.search("hello", mode="local") == "context-result"
    assert "$entity_name" in gs.build_multihop_cypher("EntityA", max_hops=2)

    merged = deduplicate_and_rerank_context(
        vector_items=[{"chunk_id": "c1", "text": "a"}, {"chunk_id": "c2", "text": "b"}],
        graph_items=[{"chunk_id": "c2", "text": "b"}, {"chunk_id": "c3", "text": "c"}],
        top_k=3,
    )
    assert [item["chunk_id"] for item in merged] == ["c2", "c1", "c3"]
    assert merged[0]["sources"] == ["vector", "graph"]


def test_fastapi_endpoints(monkeypatch, tmp_path):
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    class FakeEngine:
        aquery = AsyncMock(return_value="mocked hybrid answer")
        process_document_complete = AsyncMock(return_value=None)

    import sys
    app_module = sys.modules["src.api.app"]
    monkeypatch.setattr(app_module, "create_rag_engine", lambda: FakeEngine())

    query_resp = client.post("/query", json={"query": "What is hybrid RAG?", "mode": "hybrid"})
    assert query_resp.status_code == 200
    assert query_resp.json()["answer"] == "mocked hybrid answer"

    sample_doc = tmp_path / "note.txt"
    sample_doc.write_text("hello", encoding="utf-8")
    ingest_resp = client.post("/ingest", json={"file_path": str(sample_doc)})
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["status"] == "indexed"


def test_eval_sample_dataset_exists_and_valid():
    sample_path = PROJECT_ROOT / "eval" / "datasets" / "sample_qa.json"
    assert sample_path.exists()
    data = json.loads(sample_path.read_text(encoding="utf-8"))
    assert "results" in data and len(data["results"]) >= 1
    assert "question" in data["results"][0]
    assert "expected_answer" in data["results"][0]
