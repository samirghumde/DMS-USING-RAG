"""Hybrid Multimodal RAG package."""

from __future__ import annotations

from pathlib import Path
import sys

_VENDOR_LIGHTRAG = Path(__file__).resolve().parent.parent / ".vendor" / "LightRAG-main"
if _VENDOR_LIGHTRAG.is_dir() and str(_VENDOR_LIGHTRAG) not in sys.path:
    sys.path.append(str(_VENDOR_LIGHTRAG))

from .generation.llm_client import (
    CallbackManager,
    CircuitBreaker,
    MetricsCallback,
    ProcessingCallback,
    ProcessingEvent,
    async_retry,
    retry,
)
from .generation.prompts import (
    get_available_languages,
    get_prompt_language,
    register_prompt_language,
    reset_prompts,
    set_prompt_language,
)
from .indexing.graph_extractor import (
    AudioModalProcessor,
    VideoModalProcessor,
    is_audio_file,
    is_video_file,
)
from .ingestion.loader import (
    Parser,
    get_supported_parsers,
    list_parsers,
    register_parser,
    unregister_parser,
)
from .retrieval.hybrid_fusion import RAGAnything
from .utils.config import RAGAnythingConfig, load_config

__version__ = "1.4.1"
__author__ = "samirghumde"
__url__ = "https://github.com/samirghumde/DMS-USING-RAG"

__all__ = [
    "RAGAnything",
    "RAGAnythingConfig",
    "Parser",
    "load_config",
    "register_parser",
    "unregister_parser",
    "list_parsers",
    "get_supported_parsers",
    "retry",
    "async_retry",
    "CircuitBreaker",
    "ProcessingCallback",
    "MetricsCallback",
    "CallbackManager",
    "ProcessingEvent",
    "set_prompt_language",
    "get_prompt_language",
    "reset_prompts",
    "register_prompt_language",
    "get_available_languages",
    "AudioModalProcessor",
    "is_audio_file",
    "VideoModalProcessor",
    "is_video_file",
    "get_version",
]


def get_version() -> str:
    """Return the package version string."""
    return __version__
