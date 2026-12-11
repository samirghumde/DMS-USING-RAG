"""FastAPI backend endpoints (`ingest`, `query`, `health`) and CLI/WebUI runner."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generation.llm_client import build_models, check_ollama_reachable
from src.retrieval.hybrid_fusion import RAGAnything
from src.utils.config import PROJECT_ROOT, RAGAnythingConfig, load_config

VENDOR_LIGHTRAG_DIR = PROJECT_ROOT / ".vendor" / "LightRAG-main"
if VENDOR_LIGHTRAG_DIR.is_dir() and str(VENDOR_LIGHTRAG_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_LIGHTRAG_DIR))


class IngestRequest(BaseModel):
    file_path: str = Field(..., description="Path to a raw document to parse and index.")
    output_dir: Optional[str] = Field(None, description="Optional parsed output directory.")
    parse_method: Optional[str] = Field(None, description="Parser mode: auto, ocr, or txt.")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Question to ask the hybrid RAG engine.")
    mode: str = Field("hybrid", description="Retrieval mode: hybrid, local, global, or naive.")
    top_k: Optional[int] = Field(None, ge=1, description="Maximum chunks/entities to retrieve.")


def create_rag_engine(
    working_dir: Optional[str] = None,
    parser: Optional[str] = None,
    config_path: Optional[str | Path] = None,
) -> RAGAnything:
    """Instantiate a configured `RAGAnything` pipeline from `config.yaml` and `.env`."""
    settings = load_config(config_path=config_path)
    rag_config = RAGAnythingConfig.from_yaml(config_path=config_path)
    if working_dir:
        rag_config.working_dir = working_dir
    if parser:
        rag_config.parser = parser

    llm_func, vision_func, emb_func = build_models(settings)
    llm_model_name = settings.get("models", {}).get("llm_model", "qwen2.5:3b")

    return RAGAnything(
        config=rag_config,
        llm_model_func=llm_func,
        vision_model_func=vision_func,
        embedding_func=emb_func,
        lightrag_kwargs={"llm_model_name": llm_model_name},
    )


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    api = FastAPI(
        title="Hybrid Multimodal RAG API",
        description="Ingestion and hybrid vector + knowledge-graph retrieval endpoints.",
        version="1.4.1",
    )

    @api.get("/health")
    async def health() -> Dict[str, Any]:
        settings = load_config()
        return {
            "status": "ok",
            "models": settings.get("models", {}),
            "paths": settings.get("paths", {}),
            "retrieval": settings.get("retrieval", {}),
        }

    @api.post("/ingest")
    async def ingest(request: IngestRequest) -> Dict[str, Any]:
        target = Path(request.file_path).expanduser()
        if not target.is_absolute():
            target = (PROJECT_ROOT / target).resolve()
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {request.file_path}")

        settings = load_config()
        output_dir = request.output_dir or settings["paths"]["parsed_output_dir"]
        parse_method = request.parse_method or settings.get("ingestion", {}).get("parse_method", "auto")

        rag = create_rag_engine()
        await rag.process_document_complete(
            file_path=str(target),
            output_dir=output_dir,
            parse_method=parse_method,
        )
        return {"status": "indexed", "file": str(target), "output_dir": output_dir}

    @api.post("/query")
    async def query(request: QueryRequest) -> Dict[str, Any]:
        if request.mode not in {"hybrid", "local", "global", "naive", "mix"}:
            raise HTTPException(status_code=400, detail=f"Unsupported mode: {request.mode}")
        rag = create_rag_engine()
        kwargs: Dict[str, Any] = {}
        if request.top_k is not None:
            kwargs["top_k"] = request.top_k
        answer = await rag.aquery(request.query, mode=request.mode, **kwargs)
        return {"query": request.query, "mode": request.mode, "answer": answer}

    return api


app = create_app()


def _ensure_ollama_running(host: str) -> None:
    """Start `ollama serve` automatically if Ollama is configured and not yet reachable."""
    if check_ollama_reachable(host):
        return
    import shutil
    import subprocess
    import time

    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        print(f"⚠️  Ollama is not reachable at {host} and `ollama` binary was not found.")
        return

    print(f"Starting Ollama daemon for {host} (OLLAMA_NUM_PARALLEL=1, OLLAMA_MAX_LOADED_MODELS=2)...")
    env = {
        **os.environ,
        "OLLAMA_NUM_PARALLEL": os.getenv("OLLAMA_NUM_PARALLEL", "1"),
        "OLLAMA_MAX_LOADED_MODELS": os.getenv("OLLAMA_MAX_LOADED_MODELS", "2"),
        "OLLAMA_FLASH_ATTENTION": os.getenv("OLLAMA_FLASH_ATTENTION", "1"),
        "OLLAMA_KEEP_ALIVE": os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
    }
    subprocess.Popen(
        [ollama_bin, "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(20):
        if check_ollama_reachable(host):
            print("Ollama daemon is ready.")
            return
        time.sleep(0.25)
    print(f"⚠️  Ollama did not respond at {host} within 5s; continuing startup.")


def run_lightrag_server(host: Optional[str] = None, port: Optional[int] = None) -> None:
    """Launch the LightRAG WebUI and API server."""
    settings = load_config()
    resolved_host = host or settings["server"]["host"]
    resolved_port = port or settings["server"]["port"]
    working_dir = str(Path(settings["paths"]["processed_dir"]).resolve())
    input_dir = str(Path(settings["paths"]["raw_dir"]).resolve())

    # Export resolved paths so LightRAG's parser/pipeline resolvers match DocumentManager
    os.environ["INPUT_DIR"] = input_dir
    os.environ["WORKING_DIR"] = working_dir
    os.environ.setdefault("LOG_DIR", working_dir)

    if settings["models"]["llm_binding"].lower() == "ollama":
        _ensure_ollama_running(settings["models"]["llm_host"])

    print(f"Starting DMS USING RAG Server on {resolved_host}:{resolved_port}...")
    print(f"  Raw Data Dir:     {input_dir}")
    print(f"  Processed Dir:    {working_dir}")
    print(f"  WebUI Console:    http://localhost:{resolved_port}/webui/")
    print(f"  Workspace UI:     http://localhost:{resolved_port}/workspace/")
    print(f"  API Swagger Docs: http://localhost:{resolved_port}/docs\n")

    sys.argv = [
        "lightrag-server",
        "--host",
        str(resolved_host),
        "--port",
        str(resolved_port),
        "--working-dir",
        working_dir,
        "--input-dir",
        input_dir,
    ]
    from lightrag.api.lightrag_server import main as server_main

    server_main()


async def process_and_query(
    input_path: Optional[str] = None,
    query_text: Optional[str] = None,
    mode: str = "hybrid",
    working_dir: str = "./data/processed",
    parser: str = "mineru",
) -> None:
    """CLI helper to ingest a document and/or query the knowledge base."""
    settings = load_config()
    llm_binding = settings["models"]["llm_binding"].lower()
    llm_host = settings["models"]["llm_host"]

    if llm_binding == "ollama" and not check_ollama_reachable(llm_host):
        print(f"\nOllama server is not reachable at {llm_host}")
        print("Start Ollama using: ollama serve")
        print(f"Pull models: ollama pull {settings['models']['llm_model']}")
        print(f"             ollama pull {settings['models']['embedding_model']}\n")
        return

    rag = create_rag_engine(working_dir=working_dir, parser=parser)

    if input_path:
        path = Path(input_path).resolve()
        if not path.exists():
            print(f"File not found: {input_path}")
            return
        output_dir = settings["paths"]["parsed_output_dir"]
        await rag.process_document_complete(
            file_path=str(path),
            output_dir=output_dir,
            parse_method=settings.get("ingestion", {}).get("parse_method", "auto"),
        )
        print(f"Indexed document: {path.name}")

    if query_text:
        result = await rag.aquery(query_text, mode=mode)
        print("\n" + "=" * 50)
        print("Answer:")
        print("=" * 50)
        print(result)
        print("=" * 50 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid Multimodal RAG CLI & API Runner"
    )
    parser.add_argument("--server", action="store_true", help="Launch LightRAG API & WebUI server")
    parser.add_argument("--api", action="store_true", help="Launch the FastAPI app via uvicorn")
    parser.add_argument("--host", default=None, help="Host address")
    parser.add_argument("--port", type=int, default=None, help="Server port")
    parser.add_argument("--input", "--file", dest="input_path", default=None, help="Document path to ingest")
    parser.add_argument("--query", "-q", default=None, help="Query string")
    parser.add_argument(
        "--mode",
        "-m",
        choices=["hybrid", "local", "global", "naive"],
        default="hybrid",
        help="Retrieval mode (default: hybrid)",
    )
    parser.add_argument("--working-dir", "-w", default="./data/processed", help="Processed storage dir")
    parser.add_argument("--parser", default=os.getenv("PARSER", "mineru"), help="Parser backend")

    args = parser.parse_args()

    if args.input_path or args.query:
        asyncio.run(
            process_and_query(
                input_path=args.input_path,
                query_text=args.query,
                mode=args.mode,
                working_dir=args.working_dir,
                parser=args.parser,
            )
        )
    elif args.api:
        import uvicorn

        settings = load_config()
        uvicorn.run(
            app,
            host=args.host or settings["server"]["host"],
            port=args.port or int(settings["server"]["port"]),
        )
    else:
        run_lightrag_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()


__all__ = ["app", "create_app", "create_rag_engine", "run_lightrag_server", "process_and_query", "main"]
