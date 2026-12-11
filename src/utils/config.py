"""Configuration, status enums, and YAML/.env loaders for Hybrid RAG."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv
from lightrag.utils import get_env_value

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


class DocStatus(str, Enum):
    """Document processing status."""

    READY = "ready"
    HANDLING = "handling"
    PENDING = "pending"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"


@dataclass
class DMSUsingRAGConfig:
    """Configuration class for DMSUsingRAG with YAML and environment variable support."""

    # Directory Configuration
    # ---
    working_dir: str = field(
        default_factory=lambda: get_env_value("WORKING_DIR", "./data/processed", str)
    )
    """Directory where RAG storage and cache files are stored."""

    # Parser Configuration
    # ---
    parse_method: str = field(
        default_factory=lambda: get_env_value("PARSE_METHOD", "auto", str)
    )
    """Default parsing method for document parsing: 'auto', 'ocr', or 'txt'."""

    parser_output_dir: str = field(
        default_factory=lambda: get_env_value(
            "OUTPUT_DIR", "./data/processed/output", str
        )
    )
    """Default output directory for parsed content."""

    parser: str = field(
        default_factory=lambda: get_env_value("PARSER", "mineru", str)
    )
    """Parser selection: 'mineru', 'docling', or 'paddleocr'."""

    display_content_stats: bool = field(
        default_factory=lambda: get_env_value("DISPLAY_CONTENT_STATS", True, bool)
    )
    """Whether to display content statistics during parsing."""

    # Multimodal Processing Configuration
    # ---
    enable_image_processing: bool = field(
        default_factory=lambda: get_env_value("ENABLE_IMAGE_PROCESSING", True, bool)
    )
    """Enable image content processing."""

    enable_table_processing: bool = field(
        default_factory=lambda: get_env_value("ENABLE_TABLE_PROCESSING", True, bool)
    )
    """Enable table content processing."""

    enable_equation_processing: bool = field(
        default_factory=lambda: get_env_value(
            "ENABLE_EQUATION_PROCESSING", True, bool
        )
    )
    """Enable equation content processing."""

    enable_audio_processing: bool = field(
        default_factory=lambda: get_env_value("ENABLE_AUDIO_PROCESSING", False, bool)
    )
    """Enable audio content processing. Requires optional 'audio' dependencies."""

    enable_video_processing: bool = field(
        default_factory=lambda: get_env_value("ENABLE_VIDEO_PROCESSING", False, bool)
    )
    """Enable video content processing. Requires optional 'video' dependencies."""

    # Batch Processing Configuration
    # ---
    max_concurrent_files: int = field(
        default_factory=lambda: get_env_value("MAX_CONCURRENT_FILES", 1, int)
    )
    """Maximum number of files to process concurrently."""

    supported_file_extensions: List[str] = field(
        default_factory=lambda: [
            x.strip()
            for x in get_env_value(
                "SUPPORTED_FILE_EXTENSIONS",
                ".pdf,.jpg,.jpeg,.png,.bmp,.tiff,.tif,.gif,.webp,.doc,.docx,.ppt,.pptx,.xls,.xlsx,.txt,.md,.mp3,.wav,.flac,.m4a,.ogg,.wma,.aac,.opus,.mp4,.mov,.webm,.avi,.mkv,.flv,.wmv,.m4v",
                str,
            ).split(",")
        ]
    )
    """List of supported file extensions for batch processing."""

    recursive_folder_processing: bool = field(
        default_factory=lambda: get_env_value(
            "RECURSIVE_FOLDER_PROCESSING", True, bool
        )
    )
    """Whether to recursively process subfolders in batch mode."""

    # Context Extraction Configuration
    # ---
    context_window: int = field(
        default_factory=lambda: get_env_value("CONTEXT_WINDOW", 1, int)
    )
    """Number of pages/chunks to include before and after current item for context."""

    context_mode: str = field(
        default_factory=lambda: get_env_value("CONTEXT_MODE", "page", str)
    )
    """Context extraction mode: 'page' for page-based, 'chunk' for chunk-based."""

    max_context_tokens: int = field(
        default_factory=lambda: get_env_value("MAX_CONTEXT_TOKENS", 2000, int)
    )
    """Maximum number of tokens in extracted context."""

    include_headers: bool = field(
        default_factory=lambda: get_env_value("INCLUDE_HEADERS", True, bool)
    )
    """Whether to include document headers and titles in context."""

    include_captions: bool = field(
        default_factory=lambda: get_env_value("INCLUDE_CAPTIONS", True, bool)
    )
    """Whether to include image/table captions in context."""

    context_filter_content_types: List[str] = field(
        default_factory=lambda: [
            x.strip()
            for x in get_env_value("CONTEXT_FILTER_CONTENT_TYPES", "text", str).split(
                ","
            )
        ]
    )
    """Content types to include in context extraction (e.g., 'text', 'image', 'table')."""

    content_format: str = field(
        default_factory=lambda: get_env_value("CONTENT_FORMAT", "minerU", str)
    )
    """Default content format for context extraction when processing documents."""

    # Path Handling Configuration
    # ---
    use_full_path: bool = field(
        default_factory=lambda: get_env_value("USE_FULL_PATH", False, bool)
    )
    """Whether to use full file path (True) or just basename (False) for file references."""

    def __post_init__(self):
        """Post-initialization setup for backward compatibility."""
        legacy_parse_method = get_env_value("MINERU_PARSE_METHOD", None, str)
        if legacy_parse_method and not get_env_value("PARSE_METHOD", None, str):
            self.parse_method = legacy_parse_method
            warnings.warn(
                "MINERU_PARSE_METHOD is deprecated. Use PARSE_METHOD instead.",
                DeprecationWarning,
                stacklevel=2,
            )

    @classmethod
    def from_yaml(
        cls,
        config_path: Optional[str | Path] = None,
        env_path: Optional[str | Path] = None,
    ) -> "DMSUsingRAGConfig":
        """Build a DMSUsingRAGConfig from config.yaml with .env overrides."""
        settings = load_config(config_path=config_path, env_path=env_path)
        ingestion = settings.get("ingestion", {})
        multimodal = settings.get("multimodal", {})
        context = settings.get("context", {})
        paths = settings.get("paths", {})

        kwargs: Dict[str, Any] = {}
        mapping = {
            "working_dir": paths.get("processed_dir"),
            "parser_output_dir": paths.get("parsed_output_dir"),
            "parser": ingestion.get("parser"),
            "parse_method": ingestion.get("parse_method"),
            "max_concurrent_files": ingestion.get("max_concurrent_files"),
            "recursive_folder_processing": ingestion.get("recursive"),
            "enable_image_processing": multimodal.get("enable_image"),
            "enable_table_processing": multimodal.get("enable_table"),
            "enable_equation_processing": multimodal.get("enable_equation"),
            "enable_audio_processing": multimodal.get("enable_audio"),
            "enable_video_processing": multimodal.get("enable_video"),
            "context_window": context.get("window"),
            "context_mode": context.get("mode"),
            "max_context_tokens": context.get("max_tokens"),
            "include_headers": context.get("include_headers"),
            "include_captions": context.get("include_captions"),
        }
        for key, value in mapping.items():
            if value is not None:
                kwargs[key] = value

        return cls(**kwargs)

    @property
    def mineru_parse_method(self) -> str:
        """Deprecated alias for `parse_method`."""
        warnings.warn(
            "mineru_parse_method is deprecated. Use parse_method instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.parse_method

    @mineru_parse_method.setter
    def mineru_parse_method(self, value: str):
        """Deprecated setter for `parse_method`."""
        warnings.warn(
            "mineru_parse_method is deprecated. Use parse_method instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.parse_method = value


def load_yaml_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML configuration from `config.yaml` (returns empty dict if missing)."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config file {path}, got {type(data).__name__}")
    return data


def load_config(
    config_path: Optional[str | Path] = None,
    env_path: Optional[str | Path] = None,
    override_env: bool = False,
) -> Dict[str, Any]:
    """Load `.env` environment variables and merge with `config.yaml` defaults."""
    resolved_env = Path(env_path) if env_path else DEFAULT_ENV_PATH
    if resolved_env.exists():
        load_dotenv(dotenv_path=resolved_env, override=override_env)

    cfg = load_yaml_config(config_path)

    # Apply environment variable overrides onto top-level structured sections
    paths = cfg.setdefault("paths", {})
    paths["raw_dir"] = os.getenv("INPUT_DIR", paths.get("raw_dir", "./data/raw"))
    paths["processed_dir"] = os.getenv(
        "WORKING_DIR", paths.get("processed_dir", "./data/processed")
    )
    paths["parsed_output_dir"] = os.getenv(
        "OUTPUT_DIR", paths.get("parsed_output_dir", "./data/processed/output")
    )

    chunking = cfg.setdefault("chunking", {})
    chunking["chunk_size"] = int(os.getenv("CHUNK_SIZE", chunking.get("chunk_size", 800)))
    chunking["chunk_overlap"] = int(
        os.getenv("CHUNK_OVERLAP_SIZE", chunking.get("chunk_overlap", 80))
    )

    retrieval = cfg.setdefault("retrieval", {})
    retrieval["top_k"] = int(os.getenv("TOP_K", retrieval.get("top_k", 20)))
    retrieval["graph_traversal_depth"] = int(
        os.getenv("GRAPH_TRAVERSAL_DEPTH", retrieval.get("graph_traversal_depth", 2))
    )
    retrieval.setdefault("mode", "hybrid")

    models = cfg.setdefault("models", {})
    models["llm_binding"] = os.getenv("LLM_BINDING", models.get("llm_binding", "ollama"))
    models["llm_model"] = os.getenv("LLM_MODEL", models.get("llm_model", "qwen2.5:3b"))
    models["vision_model"] = os.getenv(
        "VISION_MODEL", models.get("vision_model", models["llm_model"])
    )
    models["llm_host"] = os.getenv(
        "LLM_BINDING_HOST", models.get("llm_host", "http://localhost:11434")
    )
    models["embedding_binding"] = os.getenv(
        "EMBEDDING_BINDING", models.get("embedding_binding", "ollama")
    )
    models["embedding_model"] = os.getenv(
        "EMBEDDING_MODEL", models.get("embedding_model", "bge-m3:latest")
    )
    models["embedding_dim"] = int(
        os.getenv("EMBEDDING_DIM", models.get("embedding_dim", 1024))
    )
    models["embedding_host"] = os.getenv(
        "EMBEDDING_BINDING_HOST",
        models.get("embedding_host", "http://localhost:11434"),
    )

    server = cfg.setdefault("server", {})
    server["host"] = os.getenv("HOST", server.get("host", "0.0.0.0"))
    server["port"] = int(os.getenv("PORT", server.get("port", 9621)))

    return cfg


__all__ = [
    "PROJECT_ROOT",
    "DATA_RAW_DIR",
    "DATA_PROCESSED_DIR",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_ENV_PATH",
    "DocStatus",
    "DMSUsingRAGConfig",
    "load_yaml_config",
    "load_config",
]
