"""Text and multimodal content chunking utilities with deterministic shared chunk IDs."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lightrag.utils import logger


def build_shared_chunk_id(doc_id: str, chunk_index: int, content: str) -> str:
    """Create a deterministic shared chunk_id linking vector chunks and graph triples."""
    digest = hashlib.md5(f"{doc_id}:{chunk_index}:{content}".encode("utf-8")).hexdigest()[:16]
    return f"chunk-{digest}"


def chunk_text_with_ids(
    text: str,
    doc_id: str = "doc",
    chunk_size: int = 1200,
    chunk_overlap: int = 100,
) -> List[Dict[str, Any]]:
    """Split text into overlapping chunks annotated with shared `chunk_id`s."""
    if not text or not text.strip():
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    step = chunk_size - chunk_overlap
    chunks: List[Dict[str, Any]] = []
    idx = 0
    pos = 0
    length = len(text)

    while pos < length:
        segment = text[pos : pos + chunk_size]
        if segment.strip():
            chunks.append(
                {
                    "chunk_id": build_shared_chunk_id(doc_id, idx, segment),
                    "doc_id": doc_id,
                    "chunk_index": idx,
                    "text": segment,
                }
            )
            idx += 1
        if pos + chunk_size >= length:
            break
        pos += step

    return chunks


def normalize_caption_list(value: Any) -> List[str]:
    """Return captions and footnotes as a clean list of strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def get_table_body(item: Dict[str, Any]) -> Any:
    """Read table content across common content-list alias fields."""
    if item.get("table_body") not in (None, ""):
        return item.get("table_body")
    if item.get("table_data") not in (None, ""):
        return item.get("table_data")
    return item.get("text", "")


def format_table_body(table_body: Any) -> str:
    """Serialize table content for prompts and chunks without dropping aliases."""
    if isinstance(table_body, str):
        return table_body
    if isinstance(table_body, list):
        if not table_body:
            return ""
        if all(isinstance(row, (list, tuple)) for row in table_body):
            rendered_rows = [
                "| " + " | ".join(str(cell) for cell in row) + " |"
                for row in table_body
            ]
            if len(rendered_rows) >= 1:
                column_count = max(len(row) for row in table_body)
                separator = "| " + " | ".join(["---"] * column_count) + " |"
                rendered_rows.insert(1, separator)
            return "\n".join(rendered_rows)
        return "\n".join(str(row) for row in table_body)
    return str(table_body)


def get_equation_text_and_format(item: Dict[str, Any]) -> Tuple[str, str]:
    """Read equation content while preserving LaTeX aliases from content lists."""
    text = str(item.get("text", "") or "").strip()
    latex = str(item.get("latex", "") or "").strip()
    equation = str(item.get("equation", "") or "").strip()
    equation_format = str(item.get("text_format", "") or "").strip()

    if text:
        equation_text = text
    elif latex:
        equation_text = latex
        if not equation_format:
            equation_format = "latex"
    elif equation:
        equation_text = equation
    else:
        equation_text = ""

    return equation_text, equation_format


def extract_section_path_from_content_list(
    content_list: List[Dict[str, Any]], current_index: Optional[int]
) -> str:
    """Build a hierarchical section path from preceding heading blocks."""
    if not content_list or current_index is None:
        return ""

    try:
        limit = max(0, int(current_index))
    except (TypeError, ValueError):
        return ""

    heading_chain: List[Tuple[int, str]] = []

    for item in content_list[:limit]:
        if not isinstance(item, dict):
            continue
        if item.get("type", "text") != "text":
            continue

        text = str(item.get("text", "") or "").strip()
        if not text:
            continue

        try:
            level = int(item.get("text_level", 0) or 0)
        except (TypeError, ValueError):
            continue

        if level <= 0:
            continue

        while heading_chain and heading_chain[-1][0] >= level:
            heading_chain.pop()
        heading_chain.append((level, text))

    return " > ".join(text for _, text in heading_chain)


def extract_neighbor_text_from_content_list(
    content_list: List[Dict[str, Any]],
    current_index: Optional[int],
    window_size: int = 3,
) -> str:
    """Collect nearby text blocks around an item index from MinerU content list."""
    if not content_list or current_index is None:
        return ""

    try:
        idx = int(current_index)
    except (TypeError, ValueError):
        return ""

    if idx < 0 or idx >= len(content_list):
        return ""

    start_idx = max(0, idx - window_size)
    end_idx = min(len(content_list), idx + window_size + 1)

    parts: List[str] = []
    for pos in range(start_idx, end_idx):
        if pos == idx:
            continue
        item = content_list[pos]
        if not isinstance(item, dict):
            continue
        if item.get("type", "text") != "text":
            continue

        text = str(item.get("text", "") or "").strip()
        if text:
            parts.append(text)

    return " ".join(parts)


def separate_content(
    content_list: List[Dict[str, Any]],
) -> Tuple[str, List[Dict[str, Any]]]:
    """Separate text content and multimodal content from a parsed content list."""
    text_parts: List[str] = []
    multimodal_items: List[Dict[str, Any]] = []

    for index, item in enumerate(content_list):
        content_type = item.get("type", "text")

        if content_type == "text":
            text = str(item.get("text", "") or "")
            if text.strip():
                text_parts.append(text)
        else:
            multimodal_item = dict(item)
            multimodal_item.setdefault("_content_list_index", index)
            if content_type == "image":
                multimodal_item.setdefault(
                    "_section_path",
                    extract_section_path_from_content_list(content_list, index),
                )
                multimodal_item.setdefault(
                    "_neighbor_text",
                    extract_neighbor_text_from_content_list(content_list, index),
                )
            multimodal_items.append(multimodal_item)

    text_content = "\n\n".join(text_parts)

    logger.info("Content separation complete:")
    logger.info(f"  - Text content length: {len(text_content)} characters")
    logger.info(f"  - Multimodal items count: {len(multimodal_items)}")

    modal_types: Dict[str, int] = {}
    for item in multimodal_items:
        modal_type = item.get("type", "unknown")
        modal_types[modal_type] = modal_types.get(modal_type, 0) + 1

    if modal_types:
        logger.info(f"  - Multimodal type distribution: {modal_types}")

    return text_content, multimodal_items


def encode_image_to_base64(image_path: str) -> str:
    """Encode an image file to a base64 string."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    except Exception as e:
        logger.error(f"Failed to encode image {image_path}: {e}")
        return ""


def validate_image_file(image_path: str, max_size_mb: int = 50) -> bool:
    """Validate that a path points to a readable, non-symlink image within size bounds."""
    try:
        path = Path(image_path)

        if not path.exists():
            logger.warning(f"Image file not found: {image_path}")
            return False

        if path.is_symlink():
            logger.warning(f"Blocking symlink for security: {image_path}")
            return False

        image_extensions = (
            ".jpg",
            ".jpeg",
            ".png",
            ".gif",
            ".bmp",
            ".webp",
            ".tiff",
            ".tif",
        )
        if not str(path).lower().endswith(image_extensions):
            logger.warning(f"File does not appear to be an image: {image_path}")
            return False

        file_size = path.stat().st_size
        if file_size > max_size_mb * 1024 * 1024:
            logger.warning(f"Image file too large ({file_size} bytes): {image_path}")
            return False

        return True
    except Exception as e:
        logger.error(f"Error validating image file {image_path}: {e}")
        return False


def get_processor_for_type(modal_processors: Dict[str, Any], content_type: str):
    """Select the appropriate multimodal processor for a given content type."""
    if content_type == "image":
        return modal_processors.get("image")
    if content_type == "table":
        return modal_processors.get("table")
    if content_type == "equation":
        return modal_processors.get("equation")
    if content_type == "audio":
        return modal_processors.get("audio") or modal_processors.get("generic")
    if content_type == "video":
        return modal_processors.get("video") or modal_processors.get("generic")
    return modal_processors.get("generic")


def get_processor_supports(proc_type: str) -> List[str]:
    """Return capability descriptions for a modal processor type."""
    supports_map = {
        "image": [
            "Image content analysis",
            "Visual understanding",
            "Image description generation",
            "Image entity extraction",
        ],
        "table": [
            "Table structure analysis",
            "Data statistics",
            "Trend identification",
            "Table entity extraction",
        ],
        "equation": [
            "Mathematical formula parsing",
            "Variable identification",
            "Formula meaning explanation",
            "Formula entity extraction",
        ],
        "audio": [
            "Speech-to-text transcription",
            "Timestamped segment extraction",
            "Audio entity extraction",
        ],
        "video": [
            "Scene detection and keyframe analysis",
            "Visual + audio dual-channel understanding",
            "Video entity extraction",
        ],
        "generic": [
            "General content analysis",
            "Structured processing",
            "Entity extraction",
        ],
    }
    return supports_map.get(proc_type, ["Basic processing"])


__all__ = [
    "build_shared_chunk_id",
    "chunk_text_with_ids",
    "normalize_caption_list",
    "get_table_body",
    "format_table_body",
    "get_equation_text_and_format",
    "extract_section_path_from_content_list",
    "extract_neighbor_text_from_content_list",
    "separate_content",
    "encode_image_to_base64",
    "validate_image_file",
    "get_processor_for_type",
    "get_processor_supports",
]
