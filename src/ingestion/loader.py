# type: ignore
"""Document loading, parsing, OMML extraction, Markdown conversion, and batch ingestion."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field
from functools import partial
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
import posixpath
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple, Union
import urllib.parse
from urllib.parse import quote
import urllib.request
from xml.etree import ElementTree as ET
import zipfile

from tqdm import tqdm

if TYPE_CHECKING:
    from PIL import Image
    from src.utils.config import DMSUsingRAGConfig

logger = logging.getLogger(__name__)


# === Asset URL Mapping ===

MEDIA_PATH_FIELDS: tuple[str, ...] = (
    "img_path",
    "table_img_path",
    "equation_img_path",
)

# Track which misconfiguration shape we have already warned about so we don't
# spam the log once per content_list item. Reset whenever the env state goes
# back to either "fully unset" or "fully set".
_MISCONFIG_WARNED: set[str] = set()


def _resolve_strip_prefix(strip_prefix: str) -> Path | None:
    try:
        return Path(strip_prefix).expanduser().resolve()
    except (OSError, RuntimeError):
        return None


def public_url_for_local_path(
    local_abs: str,
    *,
    base_url: str,
    strip_prefix: str,
) -> str | None:
    """
    Build ``https://.../relative/path`` from a local absolute path by stripping
    a known filesystem root and appending the remainder to ``base_url``.
    """
    if not local_abs or not base_url or not strip_prefix:
        return None
    root = _resolve_strip_prefix(strip_prefix)
    if root is None:
        return None
    try:
        abs_path = Path(local_abs).resolve()
        rel = abs_path.relative_to(root)
    except (ValueError, OSError, RuntimeError):
        return None
    encoded_path = quote(rel.as_posix(), safe="/")
    return f"{base_url.rstrip('/')}/{encoded_path}"


def attach_public_media_urls(item: dict) -> None:
    """
    If ``DMS_USING_RAG_PUBLIC_ASSET_BASE_URL`` and
    ``DMS_USING_RAG_PUBLIC_ASSET_STRIP_PREFIX`` are both set, add
    ``<field>_public_url`` for each non-empty media path field.

    Existing ``img_path`` / ``table_img_path`` / ``equation_img_path`` values
    are left unchanged so local file-based pipelines keep working.

    If only one of the two env vars is set, the function logs a single
    warning and returns without mutating ``item``.
    """
    base = os.environ.get("DMS_USING_RAG_PUBLIC_ASSET_BASE_URL", "").strip()
    strip = os.environ.get("DMS_USING_RAG_PUBLIC_ASSET_STRIP_PREFIX", "").strip()

    if not base and not strip:
        _MISCONFIG_WARNED.clear()
        return
    if base and not strip:
        if "base_only" not in _MISCONFIG_WARNED:
            logger.warning(
                "DMS_USING_RAG_PUBLIC_ASSET_BASE_URL is set but "
                "DMS_USING_RAG_PUBLIC_ASSET_STRIP_PREFIX is not; "
                "skipping public URL attachment."
            )
            _MISCONFIG_WARNED.add("base_only")
        return
    if strip and not base:
        if "strip_only" not in _MISCONFIG_WARNED:
            logger.warning(
                "DMS_USING_RAG_PUBLIC_ASSET_STRIP_PREFIX is set but "
                "DMS_USING_RAG_PUBLIC_ASSET_BASE_URL is not; "
                "skipping public URL attachment."
            )
            _MISCONFIG_WARNED.add("strip_only")
        return
    _MISCONFIG_WARNED.clear()

    if not isinstance(item, dict):
        return

    for media_field in MEDIA_PATH_FIELDS:
        raw = item.get(media_field)
        if not raw or not isinstance(raw, str):
            continue
        s = raw.strip()
        if not s:
            continue
        if s.startswith(("http://", "https://", "s3://")):
            continue
        url = public_url_for_local_path(s, base_url=base, strip_prefix=strip)
        if url:
            item[f"{media_field}_public_url"] = url


# === MinerU Content-List v2 Adapter ===

class MineruContentListV2Error(ValueError):
    """Raised when a value cannot be interpreted as a MinerU v2 content list."""


MINERU_V2_LAYOUT_TYPES = frozenset(
    {
        "page_header",
        "page_footer",
        "page_number",
        "page_aside_text",
        "page_footnote",
    }
)

_TEXT_TYPES = frozenset(
    {
        "title",
        "paragraph",
        # Keep direct block forms for forward compatibility with backends that
        # expose the pre-normalized layout types instead of paragraph.
        "abstract",
        "phonetic",
        "text",
    }
)
_LIST_TYPES = frozenset({"list", "index"})
_INLINE_EQUATION_TYPES = frozenset({"equation_inline", "inline_equation"})
_REFERENCE_TYPES = frozenset({"ref_text"})

_KNOWN_BLOCK_TYPES = frozenset(
    {
        *_TEXT_TYPES,
        *_LIST_TYPES,
        *_INLINE_EQUATION_TYPES,
        *_REFERENCE_TYPES,
        "image",
        "table",
        "equation_interline",
        "chart",
        "code",
        "algorithm",
        *MINERU_V2_LAYOUT_TYPES,
    }
)


def convert_mineru_content_list_v2(
    payload: Any,
    *,
    include_layout_blocks: bool = False,
) -> list[dict[str, Any]]:
    """Convert MinerU's page-grouped v2 output to DMS USING RAG's flat schema.

    Args:
        payload: Parsed JSON value. The v2 schema is ``list[list[dict]]``.
        include_layout_blocks: Keep page headers, footers, page numbers,
            aside text, and page footnotes when ``True``. They are excluded
            by default because they are layout artifacts rather than semantic
            document content.

    Returns:
        A flat list compatible with :func:`dms_using_rag.utils.separate_content`.

    Raises:
        MineruContentListV2Error: If the top-level shape is not a valid v2
            content list.
    """
    _validate_payload(payload)

    converted: list[dict[str, Any]] = []
    for page_idx, page in enumerate(payload):
        for block in page:
            item = _convert_block(
                block,
                page_idx,
                include_layout_blocks=include_layout_blocks,
            )
            if item is not None:
                converted.append(item)

    if not converted:
        raise MineruContentListV2Error(
            "MinerU content_list_v2 does not contain any supported content blocks"
        )

    return converted


def _validate_payload(payload: Any) -> None:
    if not isinstance(payload, list) or not payload:
        raise MineruContentListV2Error(
            "MinerU content_list_v2 must be a non-empty list of pages"
        )

    has_block = False
    for page_idx, page in enumerate(payload):
        if not isinstance(page, list):
            raise MineruContentListV2Error(
                f"MinerU content_list_v2 page {page_idx} must be a list"
            )
        for block_idx, block in enumerate(page):
            has_block = True
            if not isinstance(block, Mapping):
                raise MineruContentListV2Error(
                    "MinerU content_list_v2 block "
                    f"{page_idx}:{block_idx} must be an object"
                )

    if not has_block:
        raise MineruContentListV2Error(
            "MinerU content_list_v2 does not contain any content blocks"
        )


def _convert_block(
    block: Mapping[str, Any],
    page_idx: int,
    *,
    include_layout_blocks: bool,
) -> dict[str, Any] | None:
    block_type = block.get("type")
    if not isinstance(block_type, str) or not block_type.strip():
        logger.warning("Skipping MinerU content_list_v2 block without a type")
        return None
    block_type = block_type.strip()

    if block_type not in _KNOWN_BLOCK_TYPES:
        logger.warning(
            "Skipping unsupported MinerU content_list_v2 type: %s", block_type
        )
        return None

    if block_type in MINERU_V2_LAYOUT_TYPES:
        if not include_layout_blocks:
            return None
        content = _block_content(block)
        text = _text_value(
            content.get(f"{block_type}_content", content.get("text", content))
        ).strip()
        if not text:
            return None
        return _finish_item(
            {"type": block_type, "text": text}, block, page_idx, block_type
        )

    content = _block_content(block)

    if block_type in _INLINE_EQUATION_TYPES:
        equation_text = _text_value(
            content.get("math_content", content.get("text", content))
        ).strip()
        if not equation_text:
            return None
        if not equation_text.startswith("$"):
            equation_text = f"${equation_text}$"
        return _finish_item(
            {"type": "text", "text": equation_text},
            block,
            page_idx,
            block_type,
        )

    if block_type in _TEXT_TYPES:
        content_key = f"{block_type}_content"
        text = _text_value(
            content.get(
                content_key, content.get("text", content.get("content", content))
            )
        ).strip()
        if not text:
            return None

        item: dict[str, Any] = {"type": "text", "text": text}
        if block_type == "title":
            level = _positive_int(content.get("level", block.get("level")))
            if level is not None:
                item["text_level"] = level
        return _finish_item(item, block, page_idx, block_type)

    if block_type in _LIST_TYPES:
        list_items = _list_items(content.get("list_items", []))
        if not list_items:
            fallback_text = _text_value(content.get("text", content)).strip()
            if fallback_text:
                list_items = [fallback_text]
        if not list_items:
            return None

        item = {
            "type": "text",
            "text": "\n".join(list_items),
            "list_items": list_items,
        }
        list_type = content.get("list_type")
        if isinstance(list_type, str) and list_type:
            item["list_type"] = list_type
        attribute = content.get("attribute")
        if isinstance(attribute, str) and attribute:
            item["list_attribute"] = attribute
        return _finish_item(item, block, page_idx, block_type)

    if block_type in _REFERENCE_TYPES:
        text = _text_value(
            content.get(
                "ref_text_content", content.get("text", content.get("content", content))
            )
        ).strip()
        if not text:
            return None
        return _finish_item(
            {"type": "text", "text": text, "list_type": "reference_list"},
            block,
            page_idx,
            block_type,
        )

    if block_type == "image":
        item = {"type": "image", "img_path": ""}
        image_path = _source_path(content.get("image_source"))
        if image_path:
            item["img_path"] = image_path
        visual_content = _text_value(content.get("content", "")).strip()
        if visual_content:
            item["content"] = visual_content
        _copy_captions(item, content, "image")
        return _finish_item(item, block, page_idx, block_type)

    if block_type == "table":
        item = {"type": "table"}
        table_path = _source_path(content.get("image_source"))
        if table_path:
            item["img_path"] = table_path
        table_body = content.get("html")
        if table_body in (None, ""):
            table_body = content.get("table_body", content.get("table_data"))
        if table_body not in (None, ""):
            item["table_body"] = table_body
        _copy_captions(item, content, "table")
        for key in ("table_type", "table_nest_level"):
            if key in content:
                item[key] = content[key]
        return _finish_item(item, block, page_idx, block_type)

    if block_type == "equation_interline":
        item = {"type": "equation"}
        equation_text = _text_value(
            content.get("math_content", content.get("text", content.get("latex", "")))
        ).strip()
        if equation_text:
            item["text"] = equation_text
        equation_format = content.get("math_type", content.get("text_format"))
        if isinstance(equation_format, str) and equation_format:
            item["text_format"] = equation_format
        equation_path = _source_path(content.get("image_source"))
        if equation_path:
            item["img_path"] = equation_path
        return _finish_item(item, block, page_idx, block_type)

    if block_type == "chart":
        item = {"type": "chart"}
        chart_path = _source_path(content.get("image_source"))
        if chart_path:
            item["img_path"] = chart_path
        chart_content = _text_value(
            content.get("chart_content", content.get("content", ""))
        ).strip()
        if chart_content:
            item["content"] = chart_content
        _copy_captions(item, content, "chart")
        return _finish_item(item, block, page_idx, block_type)

    if block_type in {"code", "algorithm"}:
        content_key = "code_content" if block_type == "code" else "algorithm_content"
        code_content = _text_value(content.get(content_key, content.get("content", "")))
        item = {
            # The legacy flat contract represents algorithms as code blocks
            # distinguished by sub_type. Keep that contract for downstream
            # processors while retaining the original v2 type in metadata.
            "type": "code",
            "sub_type": block_type,
            "code_body": code_content.strip(),
        }
        if code_content.strip():
            item["content"] = code_content.strip()
        if block_type == "code" and content.get("code_language"):
            item["code_language"] = content["code_language"]
        caption_key = "code_caption" if block_type == "code" else "algorithm_caption"
        captions = _caption_values(content.get(caption_key))
        if captions:
            # Keep the source-specific field as well as the canonical legacy
            # alias so callers can inspect either representation.
            item[caption_key] = captions
            item["code_caption"] = captions
        footnote_key = "code_footnote" if block_type == "code" else "algorithm_footnote"
        footnotes = _caption_values(content.get(footnote_key))
        if footnotes:
            item[footnote_key] = footnotes
            item["code_footnote"] = footnotes
        return _finish_item(item, block, page_idx, block_type)

    raise AssertionError(f"Unhandled known MinerU content_list_v2 type: {block_type}")


def _finish_item(
    item: dict[str, Any],
    block: Mapping[str, Any],
    page_idx: int,
    block_type: str,
) -> dict[str, Any]:
    item["page_idx"] = _page_idx(block.get("page_idx"), page_idx)
    item["_mineru_v2_type"] = block_type

    bbox = block.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        item["bbox"] = list(bbox)

    anchor = block.get("anchor")
    if isinstance(anchor, str) and anchor.strip():
        item["anchor"] = anchor.strip()

    sub_type = block.get("sub_type")
    if sub_type is None and isinstance(block.get("content"), Mapping):
        sub_type = block["content"].get("sub_type")
    if isinstance(sub_type, str) and sub_type.strip():
        item["sub_type"] = sub_type.strip()

    return item


def _block_content(block: Mapping[str, Any]) -> dict[str, Any]:
    content = block.get("content", {})
    if isinstance(content, Mapping):
        return dict(content)
    if content in (None, ""):
        return {}
    return {"content": content}


def _page_idx(value: Any, fallback: int) -> int:
    try:
        return int(value) if value is not None else fallback
    except (TypeError, ValueError):
        return fallback


def _positive_int(value: Any) -> int | None:
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _text_value(value: Any) -> str:
    """Extract visible text while retaining inline-equation semantics."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, Mapping):
        span_type = value.get("type")
        if isinstance(span_type, str) and span_type in _INLINE_EQUATION_TYPES:
            equation = _text_value(value.get("content", value.get("text", "")))
            if not equation:
                return ""
            if equation.startswith("$"):
                return equation
            return f"${equation}$"

        content = value.get("content")
        if content not in (None, ""):
            text = _text_value(content)
            if text:
                return text
        children = value.get("children")
        if children:
            return _text_value(children)
        for key in (
            "title_content",
            "paragraph_content",
            "math_content",
            "code_content",
            "algorithm_content",
            "text",
        ):
            if key in value:
                text = _text_value(value[key])
                if text:
                    return text
        return ""
    if isinstance(value, (list, tuple)):
        return _join_text_parts([_text_value(part) for part in value])
    return str(value).strip()


def _join_text_parts(parts: list[str]) -> str:
    """Join v2 spans without merging adjacent Latin words together."""
    result = ""
    for part in parts:
        if not part:
            continue
        if (
            result
            and not result[-1].isspace()
            and not part[0].isspace()
            and _needs_span_separator(result[-1], part[0])
        ):
            result += " "
        result += part
    return result.strip()


def _needs_span_separator(left: str, right: str) -> bool:
    if left.isspace() or right.isspace():
        return False
    if _is_cjk(left) or _is_cjk(right):
        return False
    return not (right in ",.;:!?)]}" or left in "([{")


def _is_cjk(char: str) -> bool:
    return "\u3400" <= char <= "\u9fff"


def _list_items(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        text = _text_value(value)
        return [text] if text else []

    result: list[str] = []
    for entry in value:
        if isinstance(entry, Mapping):
            entry = entry.get(
                "item_content", entry.get("content", entry.get("text", entry))
            )
        text = _text_value(entry).strip()
        if text:
            result.append(text)
    return result


def _caption_values(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, Mapping):
        text = _text_value(value)
        text = text.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        if any(isinstance(entry, Mapping) and "type" in entry for entry in value):
            text = _text_value(value)
            return [text] if text else []
        result: list[str] = []
        for entry in value:
            result.extend(_caption_values(entry))
        return result
    text = _text_value(value)
    return [text] if text else []


def _copy_captions(
    item: dict[str, Any], content: Mapping[str, Any], prefix: str
) -> None:
    captions = _caption_values(content.get(f"{prefix}_caption"))
    footnotes = _caption_values(content.get(f"{prefix}_footnote"))
    if captions:
        item[f"{prefix}_caption"] = captions
    if footnotes:
        item[f"{prefix}_footnote"] = footnotes


def _source_path(source: Any) -> str:
    if isinstance(source, Mapping):
        source = source.get("path", source.get("source", source.get("url", "")))
    if isinstance(source, str):
        source = source.strip()
        # A path with an empty basename (e.g. "images/") would resolve to a
        # directory downstream and surface as a misleading per-item
        # description error; treat it as no source.
        if posixpath.basename(source.replace("\\", "/")) in ("", ".", ".."):
            return ""
        return source
    return ""


__all__ = [
    "MINERU_V2_LAYOUT_TYPES",
    "MineruContentListV2Error",
    "convert_mineru_content_list_v2",
]


# === OMML Equation Extractor ===

NS = {
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
}

_M = "{" + NS["m"] + "}"
_W = "{" + NS["w"] + "}"

# OMML "n-ary" operator characters and their LaTeX equivalents. Word stores
# the operator as a Unicode codepoint inside m:naryPr/m:chr; if the chr
# attribute is absent it defaults to the integral sign (\u222b).
_NARY_OPERATORS: Dict[str, str] = {
    "\u2211": r"\sum",  # SUMMATION
    "\u220f": r"\prod",  # PRODUCT
    "\u2210": r"\coprod",  # COPRODUCT
    "\u222b": r"\int",  # INTEGRAL
    "\u222c": r"\iint",  # DOUBLE INTEGRAL
    "\u222d": r"\iiint",  # TRIPLE INTEGRAL
    "\u222e": r"\oint",  # CONTOUR INTEGRAL
    "\u222f": r"\oiint",  # SURFACE INTEGRAL
    "\u22c3": r"\bigcup",  # N-ARY UNION
    "\u22c2": r"\bigcap",  # N-ARY INTERSECTION
    "\u2a00": r"\bigodot",
    "\u2a01": r"\bigoplus",
    "\u2a02": r"\bigotimes",
}

# A small mapping of Unicode math symbols Word likes to use in m:t runs.
# The set is intentionally minimal; anything not in the table is passed
# through unchanged so that ``\alpha`` and ``α`` both remain searchable.
_SYMBOL_TO_LATEX: Dict[str, str] = {
    "\u00b1": r"\pm",
    "\u00d7": r"\times",
    "\u00f7": r"\div",
    "\u2202": r"\partial",
    "\u2207": r"\nabla",
    "\u221a": r"\sqrt{}",  # bare radical sign (rare; m:rad handles real ones)
    "\u221e": r"\infty",
    "\u2248": r"\approx",
    "\u2260": r"\neq",
    "\u2264": r"\leq",
    "\u2265": r"\geq",
    "\u2192": r"\to",
    "\u21d2": r"\Rightarrow",
    "\u21d4": r"\Leftrightarrow",
    "\u2208": r"\in",
    "\u2209": r"\notin",
    "\u2282": r"\subset",
    "\u2286": r"\subseteq",
    "\u22c5": r"\cdot",
    "\u2026": r"\dots",
}


# --- Public API ----------------------------------------------------------


def extract_omml_equations(
    docx_path: Union[str, Path],
) -> List[Dict[str, Any]]:
    """Extract every OMML equation from a DOCX file in document order.

    Parameters
    ----------
    docx_path:
        Path to a ``.docx`` file. The file is opened read-only as a ZIP
        archive; the path itself is not modified.

    Returns
    -------
    list of dict
        One dict per equation, in document order, with the following keys:

        - ``index`` (int): zero-based position in the equation sequence.
        - ``text`` (str): LaTeX representation of the equation.
        - ``text_format`` (str): always ``"latex"``.
        - ``raw_omml`` (str): the original ``<m:oMath>`` XML, useful for
          callers that want to plug in their own converter.

    Raises
    ------
    FileNotFoundError
        If ``docx_path`` does not exist.
    ValueError
        If the file is not a valid DOCX (no ``word/document.xml``) or its
        XML cannot be parsed.

    Notes
    -----
    Both top-level ``<m:oMath>`` elements and the ``<m:oMath>`` children of
    ``<m:oMathPara>`` (display equations) are returned. Nested ``<m:oMath>``
    elements inside another ``<m:oMath>`` (which Word does not actually
    produce) are skipped to avoid duplicate extraction.
    """
    path = Path(docx_path)
    if not path.exists():
        raise FileNotFoundError(f"DOCX file does not exist: {path}")

    try:
        with zipfile.ZipFile(path, "r") as archive:
            try:
                xml_bytes = archive.read("word/document.xml")
            except KeyError as e:
                raise ValueError(
                    f"{path} does not contain word/document.xml; "
                    "is it a valid DOCX file?"
                ) from e
    except zipfile.BadZipFile as e:
        raise ValueError(f"{path} is not a valid ZIP/DOCX archive") from e

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as e:
        raise ValueError(f"Could not parse word/document.xml in {path}: {e}") from e

    results: List[Dict[str, Any]] = []
    # iter() walks the entire tree in document order, which is exactly what
    # we want: the resulting list is ordered the same way Word renders the
    # equations on screen.
    seen: set = set()
    for elem in root.iter(_M + "oMath"):
        elem_id = id(elem)
        if elem_id in seen:
            continue
        # Skip nested oMath inside another oMath (defensive; Word does not
        # nest oMath, but custom XML manipulation could).
        parent_is_omath = False
        for ancestor in root.iter(_M + "oMath"):
            if ancestor is elem:
                continue
            for child in ancestor.iter(_M + "oMath"):
                if child is elem:
                    parent_is_omath = True
                    break
            if parent_is_omath:
                break
        if parent_is_omath:
            continue

        seen.add(elem_id)
        try:
            latex = omml_to_latex(elem).strip()
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(
                "Failed to convert OMML equation #%d to LaTeX: %s. "
                "Falling back to text content.",
                len(results),
                e,
            )
            latex = "".join(elem.itertext()).strip()

        results.append(
            {
                "index": len(results),
                "text": latex,
                "text_format": "latex",
                "raw_omml": ET.tostring(elem, encoding="unicode"),
            }
        )

    logger.debug("Extracted %d OMML equations from %s", len(results), path)
    return results


def enrich_content_list_with_docx_equations(
    content_list: List[Dict[str, Any]],
    docx_path: Union[str, Path],
    *,
    page_idx_key: str = "page_idx",
    deduplicate_existing_equations: bool = True,
) -> List[Dict[str, Any]]:
    """Merge OMML equations extracted from ``docx_path`` into a parsed content list.

    The DOCX → PDF conversion that both the MinerU and Docling parsers rely on
    typically loses inline math. This helper extracts the original OMML
    equations directly from the DOCX file and inserts equation-typed blocks
    into ``content_list`` so they participate in downstream RAG indexing.

    Parameters
    ----------
    content_list:
        A list of MinerU-compatible content blocks as produced by
        :class:`dms_using_rag.parser.MineruParser` or
        :class:`dms_using_rag.parser.DoclingParser`. The list is *not* mutated;
        a new list is returned.
    docx_path:
        Path to the original ``.docx`` source.
    page_idx_key:
        Name of the page-index field on each block. Defaults to ``"page_idx"``,
        which matches both built-in parsers.
    deduplicate_existing_equations:
        When ``True`` (the default), equations already present in
        ``content_list`` (typically as ``"type": "equation"`` placeholders
        inserted by the parser) whose ``text`` matches an extracted OMML
        equation are kept and skipped. When ``False``, every extracted
        equation is appended even if a duplicate already exists.

    Returns
    -------
    list of dict
        A new content list with the extracted equations appended at the end
        (with ``page_idx`` copied from the last existing block, or 0 if the
        list is empty). Callers that need precise positional placement can
        re-sort or splice the returned list using ``raw_omml`` as a key.

    Notes
    -----
    Positioning equations within a PDF-derived content list is intrinsically
    lossy: the original DOCX paragraphs do not carry page numbers. For now
    the helper appends equations in document order at the tail of the list
    with a synthetic page index. This is sufficient for retrieval (the
    equations become indexable LaTeX text) but not for visual reconstruction.
    Callers needing positional accuracy can post-process the list using the
    ``raw_omml`` field returned by :func:`extract_omml_equations`.

    Limitations
    -----------
    - Deduplication compares the LaTeX ``text`` field exactly. It will
      therefore not match parser-emitted placeholder strings (e.g. ``"[FORMULA]"``)
      nor LaTeX produced by image-based equation OCR in MinerU/Docling, even
      when they semantically refer to the same equation. If a parser already
      emits LaTeX for some equations you may see both versions; pass
      ``deduplicate_existing_equations=False`` and post-process if you need
      a stricter merge policy.
    - All extracted equations are appended at the end of the returned list
      with ``page_idx`` copied from the last existing block (or ``0`` when
      the input is empty). Treat ``page_idx`` on enriched equations as a
      retrieval hint rather than a precise page-level location; use
      ``raw_omml`` to splice back into the correct position when ordering
      matters.
    """
    extracted = extract_omml_equations(docx_path)
    if not extracted:
        return list(content_list)

    existing_equations: set = set()
    if deduplicate_existing_equations:
        for block in content_list:
            if block.get("type") == "equation":
                text = (block.get("text") or "").strip()
                if text:
                    existing_equations.add(text)

    last_page_idx = 0
    if content_list:
        try:
            last_page_idx = int(content_list[-1].get(page_idx_key, 0) or 0)
        except (TypeError, ValueError):
            last_page_idx = 0

    enriched: List[Dict[str, Any]] = list(content_list)
    appended = 0
    for eq in extracted:
        latex = eq["text"].strip()
        if not latex:
            continue
        if deduplicate_existing_equations and latex in existing_equations:
            continue
        enriched.append(
            {
                "type": "equation",
                "img_path": "",
                "text": latex,
                "text_format": "latex",
                page_idx_key: last_page_idx,
                "_source": "omml_extractor",
            }
        )
        appended += 1

    logger.info(
        "Enriched content list with %d/%d OMML equations from %s",
        appended,
        len(extracted),
        docx_path,
    )
    return enriched


# --- OMML → LaTeX recursive transformer ----------------------------------


def omml_to_latex(element: ET.Element) -> str:
    """Convert a single ``<m:oMath>`` element (or any of its children) to LaTeX.

    The function is a small recursive descent transformer. For each known OMML
    construct it emits the canonical LaTeX form; unknown elements fall through
    to their concatenated text content so that callers always get *some*
    searchable representation.

    Parameters
    ----------
    element:
        An :class:`xml.etree.ElementTree.Element` from the OMML namespace.
        Typically the root ``<m:oMath>`` returned by
        :func:`extract_omml_equations`, but any descendant works too.

    Returns
    -------
    str
        A LaTeX string. The result is *not* wrapped in math delimiters
        (``$ ... $`` or ``\\[ ... \\]``); the caller chooses the context.
    """
    return _convert(element)


def _convert(element: Optional[ET.Element]) -> str:
    if element is None:
        return ""

    tag = _local_name(element.tag)
    handler = _HANDLERS.get(tag)
    if handler is not None:
        return handler(element)

    # Generic fallback: concatenate child conversions, then own text.
    parts = [_text_for(element)]
    for child in element:
        parts.append(_convert(child))
        if child.tail:
            parts.append(_escape_text(child.tail))
    return "".join(p for p in parts if p)


def _local_name(qname: str) -> str:
    if "}" in qname:
        return qname.split("}", 1)[1]
    return qname


def _text_for(element: ET.Element) -> str:
    if element.text is None:
        return ""
    return _escape_text(element.text)


def _escape_text(text: str) -> str:
    """Map common Word math symbols to LaTeX commands; pass through the rest."""
    if not text:
        return ""
    out = []
    for ch in text:
        replacement = _SYMBOL_TO_LATEX.get(ch)
        out.append(replacement if replacement is not None else ch)
    return "".join(out)


def _children_by_tag(element: ET.Element, tag: str) -> List[ET.Element]:
    full = _M + tag
    return [c for c in element if c.tag == full]


def _first_child(element: ET.Element, tag: str) -> Optional[ET.Element]:
    children = _children_by_tag(element, tag)
    return children[0] if children else None


def _convert_children(element: Optional[ET.Element]) -> str:
    # Tolerate a missing child element: handlers like _h_fraction or
    # _h_radical pass the result of _first_child() directly here, which can
    # be None when the source DOCX is malformed (a fraction without m:num,
    # a radical without m:e, ...). Returning "" keeps the converter on its
    # recall-over-correctness contract instead of raising.
    if element is None:
        return ""
    parts = []
    for child in element:
        parts.append(_convert(child))
        if child.tail:
            parts.append(_escape_text(child.tail))
    return "".join(parts)


# --- Per-element handlers -------------------------------------------------
#
# Each handler is responsible for producing the LaTeX equivalent of one OMML
# construct and for recursing into its semantically meaningful children.


def _h_omath(element: ET.Element) -> str:
    return _convert_children(element)


def _h_omath_para(element: ET.Element) -> str:
    # Display math container; we just join inner equations with a space.
    return " ".join(_convert(c) for c in _children_by_tag(element, "oMath"))


def _h_run(element: ET.Element) -> str:
    # m:r is a math "run" containing m:t text nodes.
    parts = []
    for t in _children_by_tag(element, "t"):
        parts.append(_text_for(t))
    return "".join(parts)


def _h_text(element: ET.Element) -> str:
    return _text_for(element)


def _h_fraction(element: ET.Element) -> str:
    num = _first_child(element, "num")
    den = _first_child(element, "den")
    return r"\frac{" + _convert_children(num) + "}{" + _convert_children(den) + "}"


def _h_superscript(element: ET.Element) -> str:
    base = _first_child(element, "e")
    sup = _first_child(element, "sup")
    return "{" + _convert_children(base) + "}^{" + _convert_children(sup) + "}"


def _h_subscript(element: ET.Element) -> str:
    base = _first_child(element, "e")
    sub = _first_child(element, "sub")
    return "{" + _convert_children(base) + "}_{" + _convert_children(sub) + "}"


def _h_sub_superscript(element: ET.Element) -> str:
    base = _first_child(element, "e")
    sub = _first_child(element, "sub")
    sup = _first_child(element, "sup")
    return (
        "{"
        + _convert_children(base)
        + "}_{"
        + _convert_children(sub)
        + "}^{"
        + _convert_children(sup)
        + "}"
    )


def _h_pre_sub_superscript(element: ET.Element) -> str:
    # m:sPre — a pre-script: prescripts to the left of the base.
    base = _first_child(element, "e")
    sub = _first_child(element, "sub")
    sup = _first_child(element, "sup")
    return (
        "{}_{"
        + _convert_children(sub)
        + "}^{"
        + _convert_children(sup)
        + "}{"
        + _convert_children(base)
        + "}"
    )


def _h_radical(element: ET.Element) -> str:
    deg = _first_child(element, "deg")
    base = _first_child(element, "e")
    base_latex = _convert_children(base)
    if deg is not None and list(deg):
        return r"\sqrt[" + _convert_children(deg) + "]{" + base_latex + "}"
    return r"\sqrt{" + base_latex + "}"


def _h_nary(element: ET.Element) -> str:
    # m:nary — n-ary operator (sum, integral, etc.). The operator character
    # lives in m:naryPr/m:chr/@m:val; defaults to the integral sign per ECMA-376.
    pr = _first_child(element, "naryPr")
    # ECMA-376 §22.1.2.74: when m:chr is absent the operator defaults to
    # the integral sign. When m:chr is present but its value is not in our
    # LaTeX table, fall back to the original Unicode character rather than
    # silently rewriting it to \int — preserving the symbol keeps the
    # equation searchable for downstream RAG even when the operator is
    # exotic (e.g. \bigsqcup, \bigwedge, custom math fonts).
    op = r"\int"
    if pr is not None:
        chr_elem = _first_child(pr, "chr")
        if chr_elem is not None:
            val = chr_elem.get(_M + "val")
            if val:
                op = _NARY_OPERATORS.get(val, val)
    sub = _first_child(element, "sub")
    sup = _first_child(element, "sup")
    base = _first_child(element, "e")
    out = op
    if sub is not None and list(sub):
        out += "_{" + _convert_children(sub) + "}"
    if sup is not None and list(sup):
        out += "^{" + _convert_children(sup) + "}"
    if base is not None:
        body = _convert_children(base)
        if body:
            out += " " + body
    return out


def _h_function(element: ET.Element) -> str:
    # m:func — applied function such as sin, cos, log, ln. fName provides
    # the function name (typically a m:r run); m:e provides the argument.
    fname = _first_child(element, "fName")
    arg = _first_child(element, "e")
    name = _convert_children(fname).strip() if fname is not None else ""
    arg_latex = _convert_children(arg) if arg is not None else ""
    # If the name matches a known LaTeX command, keep it as a control sequence.
    known = {
        "sin",
        "cos",
        "tan",
        "csc",
        "sec",
        "cot",
        "sinh",
        "cosh",
        "tanh",
        "arcsin",
        "arccos",
        "arctan",
        "log",
        "ln",
        "exp",
        "lim",
        "max",
        "min",
        "sup",
        "inf",
        "det",
        "dim",
        "ker",
    }
    if name in known:
        return f"\\{name}{{{arg_latex}}}"
    return f"{name}({arg_latex})"


def _h_delimiter(element: ET.Element) -> str:
    # m:d — delimited expression. m:dPr/@begChr and @endChr give the actual
    # opening/closing characters; defaults are parentheses.
    pr = _first_child(element, "dPr")
    beg, end, sep = "(", ")", ","
    if pr is not None:
        beg_elem = _first_child(pr, "begChr")
        end_elem = _first_child(pr, "endChr")
        sep_elem = _first_child(pr, "sepChr")
        if beg_elem is not None:
            beg = beg_elem.get(_M + "val", beg)
        if end_elem is not None:
            end = end_elem.get(_M + "val", end)
        if sep_elem is not None:
            sep = sep_elem.get(_M + "val", sep)
    inner = sep.join(_convert_children(e) for e in _children_by_tag(element, "e"))
    return (
        _delim_to_latex(beg, opening=True) + inner + _delim_to_latex(end, opening=False)
    )


def _delim_to_latex(ch: str, *, opening: bool) -> str:
    mapping = {
        "(": "(",
        ")": ")",
        "[": "[",
        "]": "]",
        "{": r"\{",
        "}": r"\}",
        "|": "|",
        "\u2016": r"\|",  # DOUBLE VERTICAL LINE
        "\u27e8": r"\langle",
        "\u27e9": r"\rangle",
        "\u230a": r"\lfloor",
        "\u230b": r"\rfloor",
        "\u2308": r"\lceil",
        "\u2309": r"\rceil",
        "": "." if opening else ".",
    }
    return mapping.get(ch, ch)


def _h_matrix(element: ET.Element) -> str:
    rows = _children_by_tag(element, "mr")
    body = []
    for row in rows:
        cells = [_convert_children(e) for e in _children_by_tag(row, "e")]
        body.append(" & ".join(cells))
    return r"\begin{matrix} " + r" \\ ".join(body) + r" \end{matrix}"


def _h_bar(element: ET.Element) -> str:
    # m:bar — accent bar; pos="top" → overline, pos="bot" → underline.
    pr = _first_child(element, "barPr")
    pos = "top"
    if pr is not None:
        pos_elem = _first_child(pr, "pos")
        if pos_elem is not None:
            pos = pos_elem.get(_M + "val", pos)
    base = _first_child(element, "e")
    inner = _convert_children(base)
    return (r"\overline{" if pos == "top" else r"\underline{") + inner + "}"


def _h_acc(element: ET.Element) -> str:
    # m:acc — accent (hat, tilde, dot, etc.). m:accPr/m:chr gives the char.
    pr = _first_child(element, "accPr")
    chr_val = "\u0302"  # combining circumflex (hat) by default
    if pr is not None:
        chr_elem = _first_child(pr, "chr")
        if chr_elem is not None:
            chr_val = chr_elem.get(_M + "val", chr_val)
    accent = {
        "\u0302": r"\hat",
        "\u0303": r"\tilde",
        "\u0304": r"\bar",
        "\u0307": r"\dot",
        "\u0308": r"\ddot",
        "\u20d7": r"\vec",
        "\u030c": r"\check",
        "\u0306": r"\breve",
    }.get(chr_val, r"\hat")
    base = _first_child(element, "e")
    return accent + "{" + _convert_children(base) + "}"


def _h_group_chr(element: ET.Element) -> str:
    # m:groupChr — group expression with a character on top or bottom (e.g.
    # an over-brace). We emit the most common forms and fall through.
    pr = _first_child(element, "groupChrPr")
    chr_val = ""
    pos = "top"
    if pr is not None:
        chr_elem = _first_child(pr, "chr")
        pos_elem = _first_child(pr, "pos")
        if chr_elem is not None:
            chr_val = chr_elem.get(_M + "val", "")
        if pos_elem is not None:
            pos = pos_elem.get(_M + "val", pos)
    base = _first_child(element, "e")
    inner = _convert_children(base)
    if chr_val == "\u23de":  # TOP CURLY BRACKET
        return r"\overbrace{" + inner + "}"
    if chr_val == "\u23df":  # BOTTOM CURLY BRACKET
        return r"\underbrace{" + inner + "}"
    if pos == "bot":
        return r"\underset{" + chr_val + "}{" + inner + "}"
    return r"\overset{" + chr_val + "}{" + inner + "}"


def _h_lim_low(element: ET.Element) -> str:
    base = _first_child(element, "e")
    lim = _first_child(element, "lim")
    return _convert_children(base) + "_{" + _convert_children(lim) + "}"


def _h_lim_upp(element: ET.Element) -> str:
    base = _first_child(element, "e")
    lim = _first_child(element, "lim")
    return _convert_children(base) + "^{" + _convert_children(lim) + "}"


def _h_box(element: ET.Element) -> str:
    return _convert_children(_first_child(element, "e"))


def _h_phantom(element: ET.Element) -> str:
    return r"\phantom{" + _convert_children(_first_child(element, "e")) + "}"


def _h_pass_through(element: ET.Element) -> str:
    """Default for elements whose semantics are 'recurse on children'."""
    return _convert_children(element)


# Map of OMML local-name → handler. Anything not listed falls through to the
# generic recursive descent in :func:`_convert`, which preserves text content.
_HANDLERS: Dict[str, Any] = {
    "oMath": _h_omath,
    "oMathPara": _h_omath_para,
    "r": _h_run,
    "t": _h_text,
    "f": _h_fraction,
    "sSup": _h_superscript,
    "sSub": _h_subscript,
    "sSubSup": _h_sub_superscript,
    "sPre": _h_pre_sub_superscript,
    "rad": _h_radical,
    "nary": _h_nary,
    "func": _h_function,
    "d": _h_delimiter,
    "m": _h_matrix,
    "bar": _h_bar,
    "acc": _h_acc,
    "groupChr": _h_group_chr,
    "limLow": _h_lim_low,
    "limUpp": _h_lim_upp,
    "box": _h_box,
    "phant": _h_phantom,
    # Pass-through containers that have no LaTeX equivalent of their own.
    "e": _h_pass_through,
    "num": _h_pass_through,
    "den": _h_pass_through,
    "sub": _h_pass_through,
    "sup": _h_pass_through,
    "deg": _h_pass_through,
    "fName": _h_pass_through,
    "lim": _h_pass_through,
    "mr": _h_pass_through,
}


# === Enhanced Markdown Converter ===

try:
    import markdown

    MARKDOWN_AVAILABLE = True
except ImportError:
    MARKDOWN_AVAILABLE = False

try:
    from weasyprint import HTML

    WEASYPRINT_AVAILABLE = True
except ImportError:
    WEASYPRINT_AVAILABLE = False

try:
    # Check if pandoc module exists (not used directly, just for detection)
    spec = importlib.util.find_spec("pandoc")
    PANDOC_AVAILABLE = spec is not None
except ImportError:
    PANDOC_AVAILABLE = False


@dataclass
class MarkdownConfig:
    """Configuration for Markdown to PDF conversion"""

    # Styling options
    css_file: Optional[str] = None
    template_file: Optional[str] = None
    page_size: str = "A4"
    margin: str = "1in"
    font_size: str = "12pt"
    line_height: str = "1.5"

    # Content options
    include_toc: bool = True
    syntax_highlighting: bool = True
    image_max_width: str = "100%"
    table_style: str = "border-collapse: collapse; width: 100%;"

    # Output options
    output_format: str = "pdf"  # pdf, html, docx
    output_dir: Optional[str] = None

    # Advanced options
    custom_css: Optional[str] = None
    metadata: Optional[Dict[str, str]] = None


class EnhancedMarkdownConverter:
    """
    Enhanced Markdown to PDF converter with multiple backends

    Supports multiple conversion methods:
    - WeasyPrint (recommended for HTML/CSS styling)
    - Pandoc (recommended for complex documents)
    - ReportLab (fallback, basic styling)
    """

    def __init__(self, config: Optional[MarkdownConfig] = None):
        """
        Initialize the converter

        Args:
            config: Configuration for conversion
        """
        self.config = config or MarkdownConfig()
        self.logger = logging.getLogger(__name__)

        # Check available backends
        self.available_backends = self._check_backends()
        self.logger.info(f"Available backends: {list(self.available_backends.keys())}")

    def _check_backends(self) -> Dict[str, bool]:
        """Check which conversion backends are available"""
        backends = {
            "weasyprint": WEASYPRINT_AVAILABLE,
            "pandoc": PANDOC_AVAILABLE,
            "markdown": MARKDOWN_AVAILABLE,
        }

        # Check if pandoc is installed on system
        try:
            subprocess.run(["pandoc", "--version"], capture_output=True, check=True)
            backends["pandoc_system"] = True
        except (subprocess.CalledProcessError, FileNotFoundError):
            backends["pandoc_system"] = False

        return backends

    def _get_default_css(self) -> str:
        """Get default CSS styling"""
        return """
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
        }

        h1, h2, h3, h4, h5, h6 {
            color: #2c3e50;
            margin-top: 1.5em;
            margin-bottom: 0.5em;
        }

        h1 { font-size: 2em; border-bottom: 2px solid #3498db; padding-bottom: 0.3em; }
        h2 { font-size: 1.5em; border-bottom: 1px solid #bdc3c7; padding-bottom: 0.2em; }
        h3 { font-size: 1.3em; }
        h4 { font-size: 1.1em; }

        p { margin-bottom: 1em; }

        code {
            background-color: #f8f9fa;
            padding: 2px 4px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
            font-size: 0.9em;
        }

        pre {
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
            border-left: 4px solid #3498db;
        }

        pre code {
            background-color: transparent;
            padding: 0;
        }

        blockquote {
            border-left: 4px solid #3498db;
            margin: 0;
            padding-left: 20px;
            color: #7f8c8d;
        }

        table {
            border-collapse: collapse;
            width: 100%;
            margin: 1em 0;
        }

        th, td {
            border: 1px solid #ddd;
            padding: 8px 12px;
            text-align: left;
        }

        th {
            background-color: #f2f2f2;
            font-weight: bold;
        }

        img {
            max-width: 100%;
            height: auto;
            display: block;
            margin: 1em auto;
        }

        ul, ol {
            margin-bottom: 1em;
        }

        li {
            margin-bottom: 0.5em;
        }

        a {
            color: #3498db;
            text-decoration: none;
        }

        a:hover {
            text-decoration: underline;
        }

        .toc {
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 2em;
        }

        .toc ul {
            list-style-type: none;
            padding-left: 0;
        }

        .toc li {
            margin-bottom: 0.3em;
        }

        .toc a {
            color: #2c3e50;
        }
        """

    def _process_markdown_content(self, content: str) -> str:
        """Process Markdown content with extensions"""
        if not MARKDOWN_AVAILABLE:
            raise RuntimeError(
                "Markdown library not available. Install with: pip install markdown"
            )

        # Configure Markdown extensions
        extensions = [
            "markdown.extensions.tables",
            "markdown.extensions.fenced_code",
            "markdown.extensions.codehilite",
            "markdown.extensions.toc",
            "markdown.extensions.attr_list",
            "markdown.extensions.def_list",
            "markdown.extensions.footnotes",
        ]

        extension_configs = {
            "codehilite": {
                "css_class": "highlight",
                "use_pygments": True,
            },
            "toc": {
                "title": "Table of Contents",
                "permalink": True,
            },
        }

        # Convert Markdown to HTML
        md = markdown.Markdown(
            extensions=extensions, extension_configs=extension_configs
        )

        html_content = md.convert(content)

        # Add CSS styling
        css = self.config.custom_css or self._get_default_css()

        # Create complete HTML document
        html_doc = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Converted Document</title>
            <style>
                {css}
            </style>
        </head>
        <body>
            {html_content}
        </body>
        </html>
        """

        return html_doc

    def convert_with_weasyprint(self, markdown_content: str, output_path: str) -> bool:
        """Convert using WeasyPrint (best for styling)"""
        if not WEASYPRINT_AVAILABLE:
            raise RuntimeError(
                "WeasyPrint not available. Install with: pip install weasyprint"
            )

        try:
            # Process Markdown to HTML
            html_content = self._process_markdown_content(markdown_content)

            # Convert HTML to PDF
            html = HTML(string=html_content)
            html.write_pdf(output_path)

            self.logger.info(
                f"Successfully converted to PDF using WeasyPrint: {output_path}"
            )
            return True

        except Exception as e:
            self.logger.error(f"WeasyPrint conversion failed: {str(e)}")
            return False

    def convert_with_pandoc(
        self, markdown_content: str, output_path: str, use_system_pandoc: bool = False
    ) -> bool:
        """Convert using Pandoc (best for complex documents)"""
        if (
            not self.available_backends.get("pandoc_system", False)
            and not use_system_pandoc
        ):
            raise RuntimeError(
                "Pandoc not available. Install from: https://pandoc.org/installing.html"
            )

        temp_md_path = None
        try:
            import subprocess

            # Create temporary markdown file
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".md", delete=False
            ) as temp_file:
                temp_file.write(markdown_content)
                temp_md_path = temp_file.name

            # Build pandoc command with wkhtmltopdf engine
            cmd = [
                "pandoc",
                temp_md_path,
                "-o",
                output_path,
                "--pdf-engine=wkhtmltopdf",
                "--standalone",
                "--toc",
                "--number-sections",
            ]

            # Run pandoc
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

            if result.returncode == 0:
                self.logger.info(
                    f"Successfully converted to PDF using Pandoc: {output_path}"
                )
                return True
            else:
                self.logger.error(f"Pandoc conversion failed: {result.stderr}")
                return False

        except Exception as e:
            self.logger.error(f"Pandoc conversion failed: {str(e)}")
            return False

        finally:
            if temp_md_path and os.path.exists(temp_md_path):
                try:
                    os.unlink(temp_md_path)
                except OSError as e:
                    self.logger.error(
                        f"Failed to clean up temp file {temp_md_path}: {str(e)}"
                    )

    def convert_markdown_to_pdf(
        self, markdown_content: str, output_path: str, method: str = "auto"
    ) -> bool:
        """
        Convert markdown content to PDF

        Args:
            markdown_content: Markdown content to convert
            output_path: Output PDF file path
            method: Conversion method ("auto", "weasyprint", "pandoc", "pandoc_system")

        Returns:
            True if conversion successful, False otherwise
        """
        if method == "auto":
            method = self._get_recommended_backend()

        try:
            if method == "weasyprint":
                return self.convert_with_weasyprint(markdown_content, output_path)
            elif method == "pandoc":
                return self.convert_with_pandoc(markdown_content, output_path)
            elif method == "pandoc_system":
                return self.convert_with_pandoc(
                    markdown_content, output_path, use_system_pandoc=True
                )
            else:
                raise ValueError(f"Unknown conversion method: {method}")

        except Exception as e:
            self.logger.error(f"{method.title()} conversion failed: {str(e)}")
            return False

    def convert_file_to_pdf(
        self, input_path: str, output_path: Optional[str] = None, method: str = "auto"
    ) -> bool:
        """
        Convert Markdown file to PDF

        Args:
            input_path: Input Markdown file path
            output_path: Output PDF file path (optional)
            method: Conversion method

        Returns:
            bool: True if conversion successful
        """
        input_path_obj = Path(input_path)

        if not input_path_obj.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        # Read markdown content
        try:
            with open(input_path_obj, "r", encoding="utf-8") as f:
                markdown_content = f.read()
        except UnicodeDecodeError:
            # Try with different encodings
            for encoding in ["gbk", "latin-1", "cp1252"]:
                try:
                    with open(input_path_obj, "r", encoding=encoding) as f:
                        markdown_content = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise RuntimeError(
                    f"Could not decode file {input_path} with any supported encoding"
                )

        # Determine output path
        if output_path is None:
            output_path = str(input_path_obj.with_suffix(".pdf"))

        return self.convert_markdown_to_pdf(markdown_content, output_path, method)

    def get_backend_info(self) -> Dict[str, Any]:
        """Get information about available backends"""
        return {
            "available_backends": self.available_backends,
            "recommended_backend": self._get_recommended_backend(),
            "config": {
                "page_size": self.config.page_size,
                "margin": self.config.margin,
                "font_size": self.config.font_size,
                "include_toc": self.config.include_toc,
                "syntax_highlighting": self.config.syntax_highlighting,
            },
        }

    def _get_recommended_backend(self) -> str:
        """Get recommended backend based on availability"""
        if self.available_backends.get("pandoc_system", False):
            return "pandoc"
        elif self.available_backends.get("weasyprint", False):
            return "weasyprint"
        else:
            return "none"


# === Document Parsers (MinerU / Docling / PaddleOCR / Registry) ===

_IS_WINDOWS: bool = platform.system() == "Windows"


# Known MinerU failure signatures mapped to actionable remediation advice.
#
# MinerU runs as a subprocess, so a broken dependency inside its own environment
# surfaces here only as an opaque traceback line. Each entry maps a substring of
# MinerU's stderr to a hint explaining what the user actually has to fix.
_MINERU_KNOWN_FAILURES: Tuple[Tuple[str, str], ...] = (
    (
        "'PageChars' object is not iterable",
        "This is a MinerU/pdftext version incompatibility, not a problem with your document.\n"
        "pdftext 0.7 changed its character-extraction API, and MinerU only handles the new\n"
        "'PageChars' return type from version 3.4.1 onward. Fix it by upgrading MinerU:\n"
        '    pip install -U "mineru[core]>=3.4.1"\n'
        "or, if you must stay on an older MinerU, pin the previous pdftext release:\n"
        '    pip install "pdftext==0.6.3"\n'
        "Office documents (.xls, .xlsx, .doc, .docx, .ppt, .pptx) trigger this most often\n"
        "because they are converted to text-based PDFs, which always take MinerU's pdftext\n"
        "path. As an immediate workaround for those formats, the Docling parser reads them\n"
        'natively without going through MinerU: DMSUsingRAGConfig(parser="docling").',
    ),
)


def _diagnose_mineru_failure(error_msg: Any) -> Optional[str]:
    """
    Match MinerU's captured error output against known failure signatures.

    Args:
        error_msg: The error output collected from MinerU (a list of lines or a string)

    Returns:
        Optional[str]: Remediation advice, or None if the failure is not recognized
    """
    if isinstance(error_msg, (list, tuple)):
        haystack = "\n".join(str(line) for line in error_msg)
    else:
        haystack = str(error_msg)

    for signature, hint in _MINERU_KNOWN_FAILURES:
        if signature in haystack:
            return hint
    return None


class MineruExecutionError(Exception):
    """catch mineru error"""

    def __init__(self, return_code, error_msg, hint: Optional[str] = None):
        self.return_code = return_code
        self.error_msg = error_msg
        # Recognize known dependency/environment failures so that users get an
        # actionable message instead of a raw MinerU traceback line.
        self.hint = hint if hint is not None else _diagnose_mineru_failure(error_msg)
        message = f"Mineru command failed with return code {return_code}: {error_msg}"
        if self.hint:
            message = f"{message}\n\n{self.hint}"
        super().__init__(message)


class Parser:
    """
    Base class for document parsing utilities.

    Defines common functionality and constants for parsing different document types.
    """

    # Define common file formats
    OFFICE_FORMATS = {".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx"}
    IMAGE_FORMATS = {".png", ".jpeg", ".jpg", ".bmp", ".tiff", ".tif", ".gif", ".webp"}
    TEXT_FORMATS = {".txt", ".md"}

    # Class-level logger
    logger = logging.getLogger(__name__)

    @staticmethod
    def _is_url(path: str) -> bool:
        """Check if the path is a URL."""
        try:
            result = urllib.parse.urlparse(str(path))
            return all([result.scheme, result.netloc])
        except ValueError:
            return False

    def _download_file(self, url: str) -> Path:
        """
        Download a file from a URL to a temporary file.
        Attempts to preserve the file extension from the URL or Content-Type header.
        """
        tmp_path = None
        response = None
        try:
            self.logger.info(f"Downloading file from URL: {url}")

            # Parse URL to get path and extension
            parsed_url = urllib.parse.urlparse(url)
            path = Path(parsed_url.path)
            suffix = path.suffix if path.suffix else ""

            # Create request with User-Agent to avoid 403 Forbidden from some sites
            req = urllib.request.Request(
                url,
                data=None,
                headers={
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36"
                },
            )

            # Open connection to get headers (with an explicit timeout to prevent hanging)
            response = urllib.request.urlopen(req, timeout=30)

            # If no extension in URL, try Content-Type header
            if not suffix:
                content_type = (
                    response.headers.get("Content-Type", "").split(";")[0].strip()
                )
                if content_type:
                    import mimetypes

                    guessed_ext = mimetypes.guess_extension(content_type)
                    if guessed_ext:
                        suffix = guessed_ext
                        self.logger.info(
                            f"Inferred file extension '{suffix}' from Content-Type: {content_type}"
                        )

            # Create a temporary file with the correct extension
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            tmp_path = Path(tmp_path)

            # Download the file content
            with open(tmp_path, "wb") as out_file:
                shutil.copyfileobj(response, out_file)

            self.logger.info(
                f"Downloaded to temporary file: {tmp_path} ({tmp_path.stat().st_size} bytes)"
            )
            return tmp_path

        except Exception as e:
            # Clean up temp file if it was created
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                    self.logger.debug(
                        f"Cleaned up temporary file after failed download: {tmp_path}"
                    )
                except Exception as cleanup_error:
                    self.logger.warning(
                        f"Failed to clean up temp file {tmp_path}: {cleanup_error}"
                    )

            self.logger.error(f"Failed to download file from {url}: {e}")
            raise RuntimeError(f"Failed to download file from {url}: {e}")
        finally:
            if response:
                response.close()

    def __init__(self) -> None:
        """Initialize the base parser."""
        pass

    @staticmethod
    def _unique_output_dir(
        base_dir: Union[str, Path], file_path: Union[str, Path]
    ) -> Path:
        """Create a unique output subdirectory for a file to prevent same-name collisions.

        When multiple files share the same name (e.g. dir1/paper.pdf and dir2/paper.pdf),
        their parser output would collide in the same output directory. This creates a
        unique subdirectory by appending a short hash of the file's absolute path. (Fixes #51)

        Args:
            base_dir: The base output directory
            file_path: Path to the input file

        Returns:
            Path like base_dir/paper_a1b2c3d4/ unique per absolute file path.
        """
        file_path = Path(file_path).resolve()
        stem = file_path.stem
        path_hash = hashlib.md5(str(file_path).encode()).hexdigest()[:8]
        return Path(base_dir) / f"{stem}_{path_hash}"

    @classmethod
    def _libreoffice_command_candidates(cls) -> List[str]:
        """Return LibreOffice executable candidates for office conversion.

        On Windows the ``libreoffice``/``soffice`` commands are frequently not
        on PATH even when LibreOffice is installed, so we also probe the
        ``.exe`` names and the standard ``Program Files`` install locations.
        """
        command_names = ["libreoffice", "soffice"]
        candidates: List[str] = []

        for command_name in command_names:
            resolved = shutil.which(command_name)
            if resolved:
                candidates.append(resolved)
            candidates.append(command_name)

        if _IS_WINDOWS:
            for command_name in ["soffice.exe", "libreoffice.exe"]:
                resolved = shutil.which(command_name)
                if resolved:
                    candidates.append(resolved)
                candidates.append(command_name)

            for env_name in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
                program_files = os.environ.get(env_name)
                if not program_files:
                    continue

                libreoffice_program = Path(program_files) / "LibreOffice" / "program"
                for exe_name in ("soffice.exe", "libreoffice.exe"):
                    exe_path = libreoffice_program / exe_name
                    if exe_path.exists():
                        candidates.append(str(exe_path))

        deduped: List[str] = []
        seen = set()
        for candidate in candidates:
            normalized = os.path.normcase(candidate)
            if normalized not in seen:
                seen.add(normalized)
                deduped.append(candidate)

        return deduped

    @classmethod
    def convert_office_to_pdf(
        cls, doc_path: Union[str, Path], output_dir: Optional[str] = None
    ) -> Path:
        """
        Convert Office document (.doc, .docx, .ppt, .pptx, .xls, .xlsx) to PDF.
        Requires LibreOffice to be installed.

        Args:
            doc_path: Path to the Office document file
            output_dir: Output directory for the PDF file

        Returns:
            Path to the generated PDF file
        """
        try:
            # Convert to Path object for easier handling
            doc_path = Path(doc_path)
            if not doc_path.exists():
                raise FileNotFoundError(f"Office document does not exist: {doc_path}")

            name_without_suff = doc_path.stem

            # Prepare output directory
            if output_dir:
                base_output_dir = Path(output_dir)
            else:
                base_output_dir = doc_path.parent / "libreoffice_output"

            base_output_dir.mkdir(parents=True, exist_ok=True)

            # Create temporary directory for PDF conversion
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)

                # Convert to PDF using LibreOffice
                cls.logger.info(
                    f"Converting {doc_path.name} to PDF using LibreOffice..."
                )

                # Try LibreOffice commands in order of preference, including
                # Windows .exe names and standard install locations.
                commands_to_try = cls._libreoffice_command_candidates()

                conversion_successful = False
                timed_out_cmd = None
                last_cmd = commands_to_try[-1]
                for cmd in commands_to_try:
                    is_last = cmd == last_cmd
                    try:
                        convert_cmd = [
                            cmd,
                            "--headless",
                            "--convert-to",
                            "pdf",
                            "--outdir",
                            str(temp_path),
                            str(doc_path),
                        ]

                        # Prepare conversion subprocess parameters.
                        # The timeout must cover a real deck on a busy CPU: a
                        # 7.4 MB PPTX measured 4 minutes under soffice on this
                        # host, and the previous hardcoded 60s killed it midway
                        # — after which the generic RuntimeError below claimed
                        # LibreOffice was not installed at all.
                        convert_subprocess_kwargs = {
                            "capture_output": True,
                            "text": True,
                            "timeout": int(
                                os.getenv("LIBREOFFICE_CONVERT_TIMEOUT", "600")
                            ),
                            "encoding": "utf-8",
                            "errors": "ignore",
                        }

                        # Hide console window on Windows
                        if _IS_WINDOWS:
                            convert_subprocess_kwargs["creationflags"] = (
                                subprocess.CREATE_NO_WINDOW
                            )

                        result = subprocess.run(
                            convert_cmd, **convert_subprocess_kwargs
                        )

                        if result.returncode == 0:
                            conversion_successful = True
                            cls.logger.info(
                                f"Successfully converted {doc_path.name} to PDF using {cmd}"
                            )
                            break
                        else:
                            cls.logger.warning(
                                f"LibreOffice command '{cmd}' failed: {result.stderr}"
                            )
                    except FileNotFoundError:
                        # Only warn when all candidates are exhausted; otherwise
                        # log at debug level so that the normal fallback from
                        # 'libreoffice' → 'soffice' does not surface a spurious
                        # WARNING to users whose system only has 'soffice'.
                        if is_last:
                            cls.logger.warning(f"LibreOffice command '{cmd}' not found")
                        else:
                            cls.logger.debug(
                                f"LibreOffice command '{cmd}' not found, "
                                f"trying next candidate"
                            )
                    except subprocess.TimeoutExpired:
                        # Recorded, not just logged: "timed out" and "not
                        # installed" need different fixes, and the final error
                        # must say which happened.
                        timed_out_cmd = cmd
                        cls.logger.warning(f"LibreOffice command '{cmd}' timed out")
                    except Exception as e:
                        cls.logger.error(
                            f"LibreOffice command '{cmd}' failed with exception: {e}"
                        )

                if not conversion_successful:
                    if timed_out_cmd is not None:
                        raise RuntimeError(
                            f"LibreOffice conversion of {doc_path.name} timed out after "
                            f"{convert_subprocess_kwargs['timeout']}s. LibreOffice IS "
                            f"installed ('{timed_out_cmd}' started); the document is "
                            "large or the host is busy. Raise LIBREOFFICE_CONVERT_TIMEOUT "
                            "or convert the document to PDF manually."
                        )
                    raise RuntimeError(
                        f"LibreOffice conversion failed for {doc_path.name}. "
                        f"Please ensure LibreOffice is installed:\n"
                        "- Windows: Download from https://www.libreoffice.org/download/download/\n"
                        "- macOS: brew install --cask libreoffice\n"
                        "- Ubuntu/Debian: sudo apt-get install libreoffice\n"
                        "- CentOS/RHEL: sudo yum install libreoffice\n"
                        "Alternatively, convert the document to PDF manually."
                    )

                # Find the generated PDF
                pdf_files = list(temp_path.glob("*.pdf"))
                if not pdf_files:
                    raise RuntimeError(
                        f"PDF conversion failed for {doc_path.name} - no PDF file generated. "
                        f"Please check LibreOffice installation or try manual conversion."
                    )

                pdf_path = pdf_files[0]
                cls.logger.info(
                    f"Generated PDF: {pdf_path.name} ({pdf_path.stat().st_size} bytes)"
                )

                # Validate the generated PDF
                if pdf_path.stat().st_size < 100:  # Very small file, likely empty
                    raise RuntimeError(
                        "Generated PDF appears to be empty or corrupted. "
                        "Original file may have issues or LibreOffice conversion failed."
                    )

                # Copy PDF to final output directory
                final_pdf_path = base_output_dir / f"{name_without_suff}.pdf"
                import shutil

                shutil.copy2(pdf_path, final_pdf_path)

                return final_pdf_path

        except Exception as e:
            cls.logger.error(f"Error in convert_office_to_pdf: {str(e)}")
            raise

    @classmethod
    def convert_text_to_pdf(
        cls, text_path: Union[str, Path], output_dir: Optional[str] = None
    ) -> Path:
        """
        Convert text file (.txt, .md) to PDF using ReportLab with full markdown support.

        Args:
            text_path: Path to the text file
            output_dir: Output directory for the PDF file

        Returns:
            Path to the generated PDF file
        """
        try:
            text_path = Path(text_path)
            if not text_path.exists():
                raise FileNotFoundError(f"Text file does not exist: {text_path}")

            # Supported text formats
            supported_text_formats = {".txt", ".md"}
            if text_path.suffix.lower() not in supported_text_formats:
                raise ValueError(f"Unsupported text format: {text_path.suffix}")

            # Read the text content
            text_content = cls._read_text_with_fallback(text_path)

            # Prepare output directory
            if output_dir:
                base_output_dir = Path(output_dir)
            else:
                base_output_dir = text_path.parent / "reportlab_output"

            base_output_dir.mkdir(parents=True, exist_ok=True)
            pdf_path = base_output_dir / f"{text_path.stem}.pdf"

            # Convert text to PDF
            cls.logger.info(f"Converting {text_path.name} to PDF...")

            try:
                from reportlab.lib.pagesizes import A4
                from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
                from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                from reportlab.lib.units import inch
                from reportlab.pdfbase import pdfmetrics
                from reportlab.pdfbase.ttfonts import TTFont

                support_chinese = True
                try:
                    if "WenQuanYi" not in pdfmetrics.getRegisteredFontNames():
                        if not Path(
                            "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc"
                        ).exists():
                            support_chinese = False
                            cls.logger.warning(
                                "WenQuanYi font not found at /usr/share/fonts/wqy-microhei/wqy-microhei.ttc. Chinese characters may not render correctly."
                            )
                        else:
                            pdfmetrics.registerFont(
                                TTFont(
                                    "WenQuanYi",
                                    "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
                                )
                            )
                except Exception as e:
                    support_chinese = False
                    cls.logger.warning(
                        f"Failed to register WenQuanYi font: {e}. Chinese characters may not render correctly."
                    )

                # Create PDF document
                doc = SimpleDocTemplate(
                    str(pdf_path),
                    pagesize=A4,
                    leftMargin=inch,
                    rightMargin=inch,
                    topMargin=inch,
                    bottomMargin=inch,
                )

                # Get styles
                styles = getSampleStyleSheet()
                normal_style = styles["Normal"]
                heading_style = styles["Heading1"]
                if support_chinese:
                    normal_style.fontName = "WenQuanYi"
                    heading_style.fontName = "WenQuanYi"

                # Try to register a font that supports Chinese characters
                # UnicodeCIDFont only supports specific CID font names:
                #   STSong-Light (Chinese), MSung-Light (Chinese Traditional),
                #   HeiseiMin-W3 / HeiseiKakuGo-W5 (Japanese),
                #   HYSMyeongJo-Medium (Korean)
                # System font names like "SimSun", "SimHei", "STHeiti" are
                # NOT valid CID names and silently fail (#24).
                try:
                    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

                    # STSong-Light is the standard CID font for Simplified
                    # Chinese and works cross-platform (reportlab ships the
                    # required CID resources internally).
                    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
                    if not support_chinese:
                        normal_style.fontName = "STSong-Light"
                        heading_style.fontName = "STSong-Light"
                except Exception:
                    pass  # Use default fonts if Chinese font setup fails

                # Build content
                story = []

                # Handle markdown or plain text
                if text_path.suffix.lower() == ".md":
                    # ReportLab Paragraph requires escaped markup; reuse inline helper.
                    lines = text_content.split("\n")
                    for line in lines:
                        line = line.strip()
                        if not line:
                            story.append(Spacer(1, 12))
                            continue

                        # Headers
                        if line.startswith("#"):
                            level = len(line) - len(line.lstrip("#"))
                            header_text = line.lstrip("#").strip()
                            if header_text:
                                header_style = ParagraphStyle(
                                    name=f"Heading{level}",
                                    parent=heading_style,
                                    fontSize=max(16 - level, 10),
                                    spaceAfter=8,
                                    spaceBefore=16 if level <= 2 else 12,
                                )
                                story.append(
                                    Paragraph(
                                        cls._process_inline_markdown(header_text),
                                        header_style,
                                    )
                                )
                        else:
                            # Regular text
                            story.append(
                                Paragraph(
                                    cls._process_inline_markdown(line), normal_style
                                )
                            )
                            story.append(Spacer(1, 6))
                else:
                    # Handle plain text files (.txt)
                    cls.logger.info(
                        f"Processing plain text file with {len(text_content)} characters..."
                    )

                    # Split text into lines and process each line
                    lines = text_content.split("\n")
                    line_count = 0

                    for line in lines:
                        line = line.rstrip()
                        line_count += 1

                        # Empty lines
                        if not line.strip():
                            story.append(Spacer(1, 6))
                            continue

                        # Regular text lines
                        # Escape special characters for ReportLab
                        safe_line = (
                            line.replace("&", "&amp;")
                            .replace("<", "&lt;")
                            .replace(">", "&gt;")
                        )

                        # Create paragraph
                        story.append(Paragraph(safe_line, normal_style))
                        story.append(Spacer(1, 3))

                    cls.logger.info(f"Added {line_count} lines to PDF")

                    # If no content was added, add a placeholder
                    if not story:
                        story.append(Paragraph("(Empty text file)", normal_style))

                # Build PDF
                doc.build(story)
                cls.logger.info(
                    f"Successfully converted {text_path.name} to PDF ({pdf_path.stat().st_size / 1024:.1f} KB)"
                )

            except ImportError:
                raise RuntimeError(
                    "reportlab is required for text-to-PDF conversion. "
                    "Please install it using: pip install reportlab"
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to convert text file {text_path.name} to PDF: {str(e)}"
                )

            # Validate the generated PDF
            if not pdf_path.exists() or pdf_path.stat().st_size < 100:
                raise RuntimeError(
                    f"PDF conversion failed for {text_path.name} - generated PDF is empty or corrupted."
                )

            return pdf_path

        except Exception as e:
            cls.logger.error(f"Error in convert_text_to_pdf: {str(e)}")
            raise

    @classmethod
    def _process_inline_markdown(cls, text: str) -> str:
        """
        Process inline markdown formatting (bold, italic, code, links)

        Args:
            text: Raw text with markdown formatting

        Returns:
            Text with ReportLab markup
        """
        import re

        # Escape special characters for ReportLab
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        # Bold text: **text** or __text__
        text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"__(.*?)__", r"<b>\1</b>", text)

        # Italic text: *text* or _text_ (but not in the middle of words)
        text = re.sub(r"(?<!\w)\*([^*\n]+?)\*(?!\w)", r"<i>\1</i>", text)
        text = re.sub(r"(?<!\w)_([^_\n]+?)_(?!\w)", r"<i>\1</i>", text)

        # Inline code: `code`
        text = re.sub(
            r"`([^`]+?)`",
            r'<font name="Courier" size="9" color="darkred">\1</font>',
            text,
        )

        # Links: [text](url) - convert to text with URL annotation
        def link_replacer(match):
            link_text = match.group(1)
            url = match.group(2).replace('"', "&quot;")
            return f'<link href="{url}" color="blue"><u>{link_text}</u></link>'

        text = re.sub(r"\[([^\]]+?)\]\(([^)]+?)\)", link_replacer, text)

        # Strikethrough: ~~text~~
        text = re.sub(r"~~(.*?)~~", r"<strike>\1</strike>", text)

        return text

    @classmethod
    def _read_text_with_fallback(cls, text_path: Path) -> str:
        """
        Read a text file, trying UTF-8 first and falling back to common
        legacy encodings. utf-8-sig also strips a UTF-8 BOM if present.
        """
        try:
            with open(text_path, "r", encoding="utf-8-sig") as f:
                return f.read()
        except UnicodeDecodeError:
            for encoding in ["gbk", "latin-1", "cp1252"]:
                try:
                    with open(text_path, "r", encoding=encoding) as f:
                        content = f.read()
                    cls.logger.info(f"Successfully read file with {encoding} encoding")
                    return content
                except UnicodeDecodeError:
                    continue
            raise RuntimeError(
                f"Could not decode text file {text_path.name} with any supported encoding"
            )

    _MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]*)\)")

    @classmethod
    def _resolve_md_image(
        cls, target: str, source_dir: Optional[Path]
    ) -> Optional[Tuple[str, List[str]]]:
        """Resolve one markdown image target to (img_path, extra_captions).

        Returns None when the reference cannot become an image block — a URL,
        a missing file, or an unreadable target — in which case the literal
        markdown text is preserved, matching what the old PDF round trip
        produced (it rendered the syntax as plain text and embedded nothing).
        """
        inner = target.strip()
        captions: List[str] = []
        # optional title: ![alt](path "title")
        title = re.search(r'\s+"([^"]*)"\s*$', inner)
        if title:
            captions.append(title.group(1))
            inner = inner[: title.start()].strip()
        # angle-bracketed targets: ![alt](<path with spaces>)
        if inner.startswith("<") and inner.endswith(">"):
            inner = inner[1:-1].strip()
        if not inner or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", inner):
            return None
        path = Path(inner)
        if not path.is_absolute():
            if source_dir is None:
                return None
            path = source_dir / path
        try:
            if not path.is_file():
                return None
        except OSError:
            return None
        return str(path.resolve()), captions

    @classmethod
    def _text_to_content_blocks(
        cls,
        text_content: str,
        is_markdown: bool,
        source_dir: Optional[Path] = None,
    ) -> List[Dict[str, Any]]:
        """
        Split raw text into MinerU-style content blocks.

        Paragraphs are delimited by blank lines; in markdown, an ATX heading
        (`# ...`) becomes its own block carrying `text_level`, and an inline
        image reference (``![alt](path)``) whose target is a readable local
        file becomes an image block shaped exactly like MinerU's
        (``img_path``/``img_caption``/``img_footnote``/``page_idx``), so it
        flows into the same multimodal pipeline as images extracted from
        PDFs. URLs and missing files stay literal text. Content inside
        fenced code blocks (``` or ~~~) is never interpreted.
        """
        # Normalize line endings up front so CRLF/CR input behaves the same
        # as LF however the text arrived (text-mode file reads translate
        # these already; raw strings passed directly have not been).
        lines = text_content.replace("\r\n", "\n").replace("\r", "\n").split("\n")

        blocks: List[Dict[str, Any]] = []
        paragraph: List[str] = []
        pending_images: List[Dict[str, Any]] = []

        def flush() -> None:
            if paragraph:
                blocks.append(
                    {"type": "text", "text": "\n".join(paragraph), "page_idx": 0}
                )
                paragraph.clear()
            if pending_images:
                blocks.extend(pending_images)
                pending_images.clear()

        in_fence = False
        fence_marker = ""
        for line in lines:
            stripped = line.strip()
            if is_markdown:
                fence = re.match(r"^(`{3,}|~{3,})", stripped)
                if fence:
                    if not in_fence:
                        in_fence = True
                        fence_marker = fence.group(1)[0] * 3
                    elif stripped.startswith(fence_marker):
                        in_fence = False
                    paragraph.append(line.rstrip())
                    continue
                if in_fence:
                    paragraph.append(line.rstrip())
                    continue
            if not stripped:
                flush()
                continue
            if is_markdown:
                heading = re.match(r"^(#{1,6})\s+(.+)$", stripped)
                if heading:
                    flush()
                    blocks.append(
                        {
                            "type": "text",
                            "text": heading.group(2).strip(),
                            "text_level": len(heading.group(1)),
                            "page_idx": 0,
                        }
                    )
                    continue
                if cls._MD_IMAGE_RE.search(stripped):
                    # A line that is nothing but image reference(s) becomes
                    # image block(s) in place; a reference inside a sentence
                    # keeps the sentence (alt text substituted in) and emits
                    # the image block after the enclosing paragraph.
                    standalone = not cls._MD_IMAGE_RE.sub("", stripped).strip()
                    line_images: List[Dict[str, Any]] = []

                    def replace(match: "re.Match[str]") -> str:
                        alt = match.group(1).strip()
                        resolved = cls._resolve_md_image(match.group(2), source_dir)
                        if resolved is None:
                            return match.group(0)  # keep literal text
                        img_path, extra = resolved
                        line_images.append(
                            {
                                "type": "image",
                                "img_path": img_path,
                                "img_caption": ([alt] if alt else []) + extra,
                                "img_footnote": [],
                                "page_idx": 0,
                            }
                        )
                        return "" if standalone else alt

                    remainder = cls._MD_IMAGE_RE.sub(replace, stripped).strip()
                    if line_images:
                        if standalone:
                            flush()
                            blocks.extend(line_images)
                            if remainder:  # unresolvable refs stay as text
                                paragraph.append(remainder)
                        else:
                            paragraph.append(remainder)
                            pending_images.extend(line_images)
                        continue
            paragraph.append(line.rstrip())
        flush()

        return blocks

    def parse_text_file(
        self,
        text_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Parse a plain text or markdown file directly into content blocks.

        The content is already text, so no rendering or OCR is involved:
        historically these files were rendered to PDF with ReportLab and
        re-parsed with the OCR pipeline, which was slower and exposed them
        to PDF-rendering failure modes (#24, #226, #316, #331).

        Args:
            text_path: Path to the text file (.txt, .md)
            output_dir: Accepted for signature compatibility; no artifacts
                        are written since no conversion takes place
            lang: Accepted for signature compatibility; no OCR is involved
            **kwargs: Accepted for signature compatibility

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        text_path = Path(text_path)
        if not text_path.exists():
            raise FileNotFoundError(f"Text file does not exist: {text_path}")
        if text_path.suffix.lower() not in self.TEXT_FORMATS:
            raise ValueError(f"Unsupported text format: {text_path.suffix}")

        text_content = self._read_text_with_fallback(text_path)
        return self._text_to_content_blocks(
            text_content,
            is_markdown=text_path.suffix.lower() == ".md",
            source_dir=text_path.parent,
        )

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[str] = None,
        method: str = "auto",
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Abstract method to parse PDF document.
        Must be implemented by subclasses.

        Args:
            pdf_path: Path to the PDF file
            output_dir: Output directory path
            method: Parsing method (auto, txt, ocr)
            lang: Document language for OCR optimization
            **kwargs: Additional parameters for parser-specific command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        raise NotImplementedError("parse_pdf must be implemented by subclasses")

    def parse_image(
        self,
        image_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Abstract method to parse image document.
        Must be implemented by subclasses.

        Note: Different parsers may support different image formats.
        Check the specific parser's documentation for supported formats.

        Args:
            image_path: Path to the image file
            output_dir: Output directory path
            lang: Document language for OCR optimization
            **kwargs: Additional parameters for parser-specific command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        raise NotImplementedError("parse_image must be implemented by subclasses")

    def parse_document(
        self,
        file_path: Union[str, Path],
        method: str = "auto",
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Abstract method to parse a document.
        Must be implemented by subclasses.

        Args:
            file_path: Path to the file to be parsed
            method: Parsing method (auto, txt, ocr)
            output_dir: Output directory path
            lang: Document language for OCR optimization
            **kwargs: Additional parameters for parser-specific command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        raise NotImplementedError("parse_document must be implemented by subclasses")

    def check_installation(self) -> bool:
        """
        Abstract method to check if the parser is properly installed.
        Must be implemented by subclasses.

        Returns:
            bool: True if installation is valid, False otherwise
        """
        raise NotImplementedError(
            "check_installation must be implemented by subclasses"
        )


class MineruParser(Parser):
    """
    MinerU 2.0 document parsing utility class

    Supports parsing PDF and image documents, converting the content into structured data
    and generating markdown and JSON output.

    Note: Office documents are no longer directly supported. Please convert them to PDF first.
    """

    __slots__ = ()

    # Class-level logger
    logger = logging.getLogger(__name__)

    def __init__(self) -> None:
        """Initialize MineruParser"""
        super().__init__()

    @classmethod
    def _prepare_image_for_mineru(cls, img: "Image.Image") -> "Image.Image":
        """Normalize image modes before writing PNG for MinerU.

        RGBA/LA/P are composited onto white using the alpha channel. LA must be
        converted to RGBA first; pasting LA without a mask drops transparency.
        """
        from PIL import Image

        if img.mode in ("RGBA", "LA", "P"):
            if img.mode in ("P", "LA"):
                img = img.convert("RGBA")
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[-1])
            return background
        if img.mode not in ("RGB", "L"):
            return img.convert("RGB")
        return img

    @classmethod
    def _is_mineru_unsafe_windows_path(cls, path: Union[str, Path]) -> bool:
        if not _IS_WINDOWS:
            return False

        path = Path(path)
        path_text = str(path)
        try:
            path_text.encode("ascii")
        except UnicodeEncodeError:
            return True

        return any(
            part.endswith((" ", ".")) for part in path.parts
        ) or path.stem.endswith((" ", "."))

    @classmethod
    def _mineru_safe_path_hash(cls, path: Union[str, Path]) -> str:
        path_text = str(Path(path).resolve())
        return hashlib.md5(path_text.encode("utf-8")).hexdigest()[:10]

    @classmethod
    def _prepare_mineru_paths(
        cls,
        input_path: Union[str, Path],
        output_dir: Union[str, Path],
        hash_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[Path, Path, str, Optional[Path]]:
        input_path = Path(input_path)
        output_dir = Path(output_dir)
        hash_source = Path(hash_path) if hash_path is not None else input_path

        input_is_unsafe = cls._is_mineru_unsafe_windows_path(input_path)
        output_is_unsafe = cls._is_mineru_unsafe_windows_path(output_dir)
        if not input_is_unsafe and not output_is_unsafe:
            return input_path, output_dir, input_path.stem, None

        path_hash = cls._mineru_safe_path_hash(hash_source)
        temp_dir = Path(tempfile.mkdtemp(prefix="dms_using_rag_mineru_"))

        mineru_input_path = input_path
        if input_is_unsafe:
            suffix = input_path.suffix.lower()
            mineru_input_path = temp_dir / f"input_{path_hash}{suffix}"
            shutil.copy2(input_path, mineru_input_path)

        mineru_output_dir = output_dir
        if output_is_unsafe:
            mineru_output_dir = temp_dir / f"mineru_{path_hash}"
            mineru_output_dir.mkdir(parents=True, exist_ok=True)

        return mineru_input_path, mineru_output_dir, mineru_input_path.stem, temp_dir

    @classmethod
    def _copy_mineru_output_tree(cls, source_dir: Path, target_dir: Path) -> None:
        if source_dir == target_dir:
            return

        target_dir.mkdir(parents=True, exist_ok=True)
        if not source_dir.exists():
            return

        for item in source_dir.iterdir():
            target = target_dir / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)

    @classmethod
    def _cleanup_mineru_temp_dir(cls, temp_dir: Optional[Path]) -> None:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    @classmethod
    def _run_mineru_command(
        cls,
        input_path: Union[str, Path],
        output_dir: Union[str, Path],
        method: str = "auto",
        lang: Optional[str] = None,
        backend: Optional[str] = None,
        start_page: Optional[int] = None,
        end_page: Optional[int] = None,
        formula: bool = True,
        table: bool = True,
        device: Optional[str] = None,
        source: Optional[str] = None,
        vlm_url: Optional[str] = None,
        timeout: Optional[int] = None,
        **kwargs,
    ) -> None:
        """
        Run mineru command line tool

        Args:
            input_path: Path to input file or directory
            output_dir: Output directory path
            method: Parsing method (auto, txt, ocr)
            lang: Document language for OCR optimization
            backend: Parsing backend
            start_page: Starting page number (0-based)
            end_page: Ending page number (0-based)
            formula: Enable formula parsing
            table: Enable table parsing
            device: Inference device
            source: Model source
            vlm_url: When the backend is `vlm-http-client`, you need to specify the server_url
            timeout: Maximum seconds to wait for MinerU to complete. None means no limit.
                     Raises TimeoutError if the process does not finish within this duration.
            **kwargs: Additional parameters for subprocess (e.g., env)
        """
        cmd = [
            "mineru",
            "-p",
            str(input_path),
            "-o",
            str(output_dir),
            "-m",
            method,
        ]

        if backend:
            cmd.extend(["-b", backend])
        if source:
            cmd.extend(["--source", source])
        if lang:
            cmd.extend(["-l", lang])
        if start_page is not None:
            cmd.extend(["-s", str(start_page)])
        if end_page is not None:
            cmd.extend(["-e", str(end_page)])
        if not formula:
            cmd.extend(["-f", "false"])
        if not table:
            cmd.extend(["-t", "false"])
        if device:
            cmd.extend(["-d", device])
        if vlm_url:
            cmd.extend(["-u", vlm_url])

        output_lines = []
        error_lines = []

        # Handle and validate environment variables
        custom_env = kwargs.pop("env", None)

        # Validate env if provided
        if custom_env is not None:
            if not isinstance(custom_env, dict):
                raise TypeError(
                    f"env must be a dictionary, got {type(custom_env).__name__}"
                )
            for k, v in custom_env.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise TypeError("env keys and values must be strings")

        # Check for unsupported arguments to fail fast
        if kwargs:
            unsupported = ", ".join(kwargs.keys())
            raise TypeError(
                f"MineruParser._run_mineru_command received unexpected keyword argument(s): {unsupported}"
            )

        try:
            # Prepare subprocess parameters to hide console window on Windows
            import threading
            from queue import Queue, Empty

            # Log the command being executed
            cls.logger.info(f"Executing mineru command: {' '.join(cmd)}")

            env = None
            if custom_env:
                env = os.environ.copy()
                env.update(custom_env)

            subprocess_kwargs = {
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "errors": "ignore",
                "bufsize": 1,  # Line buffered
                "env": env,
            }

            # Hide console window on Windows
            if _IS_WINDOWS:
                subprocess_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            # Function to read output from subprocess and add to queue
            def enqueue_output(pipe, queue, prefix):
                try:
                    for line in iter(pipe.readline, ""):
                        if line.strip():  # Only add non-empty lines
                            queue.put((prefix, line.strip()))
                    pipe.close()
                except Exception as e:
                    queue.put((prefix, f"Error reading {prefix}: {e}"))

            # Start subprocess
            process = subprocess.Popen(cmd, **subprocess_kwargs)

            # Create queues for stdout and stderr
            stdout_queue = Queue()
            stderr_queue = Queue()

            # Start threads to read output
            stdout_thread = threading.Thread(
                target=enqueue_output, args=(process.stdout, stdout_queue, "STDOUT")
            )
            stderr_thread = threading.Thread(
                target=enqueue_output, args=(process.stderr, stderr_queue, "STDERR")
            )

            stdout_thread.daemon = True
            stderr_thread.daemon = True
            stdout_thread.start()
            stderr_thread.start()

            # Process output in real time
            start_time = time.monotonic()

            while process.poll() is None:
                # Check stdout queue
                try:
                    while True:
                        prefix, line = stdout_queue.get_nowait()
                        output_lines.append(line)
                        # Log mineru output with INFO level, prefixed with [MinerU]
                        cls.logger.info(f"[MinerU] {line}")
                except Empty:
                    pass

                # Check stderr queue
                try:
                    while True:
                        prefix, line = stderr_queue.get_nowait()
                        # Log mineru errors with WARNING level
                        if "warning" in line.lower():
                            cls.logger.warning(f"[MinerU] {line}")
                        elif "error" in line.lower():
                            cls.logger.error(f"[MinerU] {line}")
                            error_message = line.split("\n")[0]
                            error_lines.append(error_message)
                        else:
                            cls.logger.info(f"[MinerU] {line}")
                except Empty:
                    pass

                # Enforce timeout — kill the process and raise if exceeded
                if timeout is not None and (time.monotonic() - start_time) > timeout:
                    process.kill()
                    process.wait()
                    # Give reader threads a moment to drain before raising
                    stdout_thread.join(timeout=1)
                    stderr_thread.join(timeout=1)
                    raise TimeoutError(
                        f"MinerU did not finish within {timeout}s. "
                        "This often means a model download is stuck due to network issues. "
                        "Check your internet connection or pre-download the required models."
                    )

                # Small delay to prevent busy waiting
                time.sleep(0.1)

            # Process any remaining output after process completion
            try:
                while True:
                    prefix, line = stdout_queue.get_nowait()
                    output_lines.append(line)
                    cls.logger.info(f"[MinerU] {line}")
            except Empty:
                pass

            try:
                while True:
                    prefix, line = stderr_queue.get_nowait()
                    if "warning" in line.lower():
                        cls.logger.warning(f"[MinerU] {line}")
                    elif "error" in line.lower():
                        cls.logger.error(f"[MinerU] {line}")
                        error_message = line.split("\n")[0]
                        error_lines.append(error_message)
                    else:
                        cls.logger.info(f"[MinerU] {line}")
            except Empty:
                pass

            # Wait for process to complete and get return code
            return_code = process.wait()

            # Wait for threads to finish
            stdout_thread.join(timeout=5)
            stderr_thread.join(timeout=5)

            if return_code != 0 or error_lines:
                cls.logger.info("[MinerU] Command executed failed")
                hint = _diagnose_mineru_failure(error_lines)
                if hint:
                    cls.logger.error(f"[MinerU] {hint}")
                raise MineruExecutionError(return_code, error_lines, hint=hint)
            else:
                cls.logger.info("[MinerU] Command executed successfully")

        except MineruExecutionError:
            raise
        except subprocess.CalledProcessError as e:
            cls.logger.error(f"Error running mineru subprocess command: {e}")
            cls.logger.error(f"Command: {' '.join(cmd)}")
            cls.logger.error(f"Return code: {e.returncode}")
            raise
        except FileNotFoundError:
            raise RuntimeError(
                "mineru command not found. Please ensure MinerU 2.0 is properly installed:\n"
                "pip install -U 'mineru[core]' or uv pip install -U 'mineru[core]'"
            )
        except Exception as e:
            error_message = f"Unexpected error running mineru command: {e}"
            cls.logger.error(error_message)
            raise RuntimeError(error_message) from e

    @classmethod
    def _find_mineru_output_files(
        cls, output_dir: Path, file_stem: str, method: str
    ) -> Tuple[Path, Path, Optional[Path], Path, bool]:
        """Locate MinerU outputs, preferring the structured v2 content list."""
        output_dir = Path(output_dir)
        file_stem_subdir = output_dir / file_stem

        search_dirs = [output_dir]
        if file_stem_subdir.is_dir():
            method_dir = file_stem_subdir / method
            nested_dirs = sorted(
                (path for path in file_stem_subdir.iterdir() if path.is_dir()),
                key=lambda path: path.name,
            )
            # Prefer the requested backend directory, then inspect any actual
            # directory emitted by newer MinerU backends.
            search_dirs.extend(
                path
                for path in [method_dir, file_stem_subdir, *nested_dirs]
                if path not in search_dirs
            )

        # Keep all candidates instead of resolving each filename independently.
        # MinerU bundles can contain the exact legacy file and a generic v2 file
        # side by side, in which case v2 must win. Conversely, a generic file in
        # a shared output root must not shadow an exact artifact in the
        # document-scoped `<output>/<stem>/...` tree.
        candidate_specs = (
            ("v2", True, f"{file_stem}_content_list_v2.json"),
            ("v2", False, "content_list_v2.json"),
            ("legacy", True, f"{file_stem}_content_list.json"),
            ("legacy", False, "content_list.json"),
        )
        candidates = []
        seen_paths = set()
        for directory_index, directory in enumerate(search_dirs):
            for content_version, is_exact, filename in candidate_specs:
                candidate = directory / filename
                if not candidate.is_file() or candidate in seen_paths:
                    continue
                seen_paths.add(candidate)
                is_document_scoped = (
                    file_stem_subdir.is_dir()
                    and candidate.parent.is_relative_to(file_stem_subdir)
                )
                candidates.append(
                    {
                        "path": candidate,
                        "version": content_version,
                        "is_exact": is_exact,
                        "is_document_scoped": is_document_scoped,
                        "directory_index": directory_index,
                    }
                )

        def candidate_key(
            candidate: Dict[str, Any],
        ) -> Tuple[int, int, int, int]:
            """Rank candidates by bundle scope, schema version, and specificity."""
            return (
                int(candidate["is_document_scoped"]),
                int(candidate["version"] == "v2"),
                int(candidate["is_exact"]),
                -candidate["directory_index"],
            )

        selected_candidate = max(candidates, key=candidate_key, default=None)
        v2_candidate = (
            selected_candidate
            if selected_candidate is not None and selected_candidate["version"] == "v2"
            else None
        )
        v2_file = v2_candidate["path"] if v2_candidate is not None else None

        legacy_candidates = [
            candidate for candidate in candidates if candidate["version"] == "legacy"
        ]
        if v2_candidate is not None:
            # A legacy companion in the same directory is the safest fallback
            # (and handles generic/exact pairs produced by one MinerU run).
            legacy_file_candidate = max(
                legacy_candidates,
                key=lambda candidate: (
                    int(candidate["path"].parent == v2_candidate["path"].parent),
                    *candidate_key(candidate),
                ),
                default=None,
            )
        else:
            legacy_file_candidate = selected_candidate
        legacy_file = (
            legacy_file_candidate["path"]
            if legacy_file_candidate is not None
            and legacy_file_candidate["version"] == "legacy"
            else None
        )

        selected_file = v2_file or legacy_file

        if selected_file is None:
            fallback_dir = (
                file_stem_subdir / method if file_stem_subdir.is_dir() else output_dir
            )
            selected_file = fallback_dir / f"{file_stem}_content_list.json"
            images_base_dir = fallback_dir
        else:
            images_base_dir = selected_file.parent

        markdown_file = selected_file.parent / f"{file_stem}.md"
        if not markdown_file.is_file():
            full_markdown_file = selected_file.parent / "full.md"
            if full_markdown_file.is_file():
                markdown_file = full_markdown_file

        return (
            markdown_file,
            selected_file,
            legacy_file if v2_file is not None else None,
            images_base_dir,
            v2_file is not None,
        )

    @classmethod
    def _read_output_files(
        cls,
        output_dir: Path,
        file_stem: str,
        method: str = "auto",
        include_layout_blocks: bool = False,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        Read the output files generated by mineru

        Args:
            output_dir: Output directory
            file_stem: File name without extension
            method: Parsing method (used as fallback if subdirectory scan fails)
            include_layout_blocks: Keep v2 page headers, footers, page numbers,
                aside text, and page footnotes when true.

        Returns:
            Tuple containing (content list JSON, Markdown text)
        """
        (
            md_file,
            json_file,
            legacy_json_file,
            images_base_dir,
            is_v2,
        ) = cls._find_mineru_output_files(output_dir, file_stem, method)

        if is_v2:
            cls.logger.info(f"Using MinerU structured content list: {json_file}")
        elif not json_file.is_file():
            cls.logger.debug(
                f"No MinerU content list found, checked output directory: {json_file}"
            )

        def read_markdown(path: Path) -> str:
            if not path.is_file():
                return ""
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return f.read()
            except OSError as e:
                cls.logger.warning(f"Could not read markdown file {path}: {e}")
                return ""

        # Read markdown content. If v2 later falls back to a legacy file in a
        # different directory, this value is refreshed alongside the content list.
        md_content = read_markdown(md_file)

        # Read JSON content list. A malformed or empty v2 file should not make
        # otherwise usable legacy MinerU output unreadable.
        content_list: List[Dict[str, Any]] = []
        content_file_used = json_file
        if json_file.is_file():
            try:

                def load_json(path: Path) -> Any:
                    with open(path, "r", encoding="utf-8") as f:
                        return json.load(f)

                try:
                    raw_content = load_json(json_file)
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                    if (
                        not is_v2
                        or legacy_json_file is None
                        or not legacy_json_file.is_file()
                    ):
                        raise
                    cls.logger.warning(
                        f"Could not read MinerU v2 content list {json_file}: {error}"
                    )
                    raw_content = load_json(legacy_json_file)
                    content_file_used = legacy_json_file
                    images_base_dir = legacy_json_file.parent
                    is_v2 = False
                    fallback_md = legacy_json_file.parent / f"{file_stem}.md"
                    if not fallback_md.is_file():
                        fallback_md = legacy_json_file.parent / "full.md"
                    if fallback_md.is_file():
                        md_file = fallback_md
                        md_content = read_markdown(md_file)
                    cls.logger.info(
                        f"Falling back to legacy MinerU content list: {legacy_json_file}"
                    )

                if is_v2:
                    try:
                        content_list = convert_mineru_content_list_v2(
                            raw_content,
                            include_layout_blocks=include_layout_blocks,
                        )
                    except MineruContentListV2Error as error:
                        cls.logger.warning(
                            f"Could not parse MinerU v2 content list {json_file}: {error}"
                        )
                        content_list = []

                    # A valid v2 file containing only filtered layout blocks is
                    # not useful to ingestion either, so use legacy output when
                    # it is available.
                    if (
                        not content_list
                        and legacy_json_file is not None
                        and legacy_json_file.is_file()
                    ):
                        raw_content = load_json(legacy_json_file)
                        content_list = raw_content
                        content_file_used = legacy_json_file
                        images_base_dir = legacy_json_file.parent
                        fallback_md = legacy_json_file.parent / f"{file_stem}.md"
                        if not fallback_md.is_file():
                            fallback_md = legacy_json_file.parent / "full.md"
                        if fallback_md.is_file():
                            md_file = fallback_md
                            md_content = read_markdown(md_file)
                        cls.logger.info(
                            f"Falling back to legacy MinerU content list: {legacy_json_file}"
                        )
                else:
                    content_list = raw_content

                if not isinstance(content_list, list):
                    raise ValueError("MinerU content list must be a JSON array")

                # Normalize MinerU field aliases to the names expected by the
                # existing modal processors.
                field_aliases = {
                    "img_caption": "image_caption",
                    "img_footnote": "image_footnote",
                }
                for item in content_list:
                    if isinstance(item, dict):
                        for old_name, new_name in field_aliases.items():
                            if old_name in item and new_name not in item:
                                item[new_name] = item[old_name]
                            elif new_name in item and old_name not in item:
                                item[old_name] = item[new_name]

                # Always fix relative paths in content_list to absolute paths.
                cls.logger.info(
                    f"Fixing image paths in {content_file_used} with base directory: {images_base_dir}"
                )
                for item in content_list:
                    if isinstance(item, dict):
                        for field_name in [
                            "img_path",
                            "table_img_path",
                            "equation_img_path",
                        ]:
                            if field_name in item and item[field_name]:
                                img_path = item[field_name]
                                absolute_img_path = (
                                    images_base_dir / img_path
                                ).resolve()

                                # Security check: ensure the image path is within the base directory.
                                resolved_base = images_base_dir.resolve()
                                if not absolute_img_path.is_relative_to(resolved_base):
                                    cls.logger.warning(
                                        f"Potential path traversal detected in {field_name}: {img_path}. Skipping."
                                    )
                                    item[field_name] = ""
                                    continue

                                item[field_name] = str(absolute_img_path)

                        attach_public_media_urls(item)

            except Exception as e:
                cls.logger.warning(f"Could not read JSON file {json_file}: {e}")

        return content_list, md_content

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[str] = None,
        method: str = "auto",
        lang: Optional[str] = None,
        include_layout_blocks: bool = False,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Parse PDF document using MinerU 2.0

        Args:
            pdf_path: Path to the PDF file
            output_dir: Output directory path
            method: Parsing method (auto, txt, ocr)
            lang: Document language for OCR optimization
            include_layout_blocks: Keep MinerU v2 page-level layout blocks
                such as headers and page numbers.
            **kwargs: Additional parameters for mineru command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        try:
            # Convert to Path object for easier handling
            pdf_path = Path(pdf_path)
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")

            # Prepare output directory — use unique subdirectory to prevent
            # same-name file collisions when output_dir is shared (#51)
            if output_dir:
                base_output_dir = self._unique_output_dir(output_dir, pdf_path)
            else:
                base_output_dir = pdf_path.parent / "mineru_output"

            base_output_dir.mkdir(parents=True, exist_ok=True)

            mineru_input_path, mineru_output_dir, file_stem, temp_dir = (
                self._prepare_mineru_paths(pdf_path, base_output_dir)
            )

            try:
                # Run mineru command
                self._run_mineru_command(
                    input_path=mineru_input_path,
                    output_dir=mineru_output_dir,
                    method=method,
                    lang=lang,
                    **kwargs,
                )

                self._copy_mineru_output_tree(mineru_output_dir, base_output_dir)

                # Read the generated output files
                # Map backend to expected output directory name for better compatibility
                # MinerU 2.7.0+ uses different directory names based on backend:
                # - pipeline -> auto/
                # - vlm-* -> vlm/
                # - hybrid-* -> hybrid_auto/
                # Note: _read_output_files() will scan subdirectories automatically,
                # so this mapping is just for optimization and fallback
                # Use `or ""` to handle both missing keys and explicit None values
                backend = kwargs.get("backend") or ""
                if backend.startswith("vlm-"):
                    method = "vlm"
                elif backend.startswith("hybrid-"):
                    method = "hybrid_auto"

                content_list, _ = self._read_output_files(
                    base_output_dir,
                    file_stem,
                    method=method,
                    include_layout_blocks=include_layout_blocks,
                )
                return content_list
            finally:
                self._cleanup_mineru_temp_dir(temp_dir)

        except MineruExecutionError:
            raise
        except Exception as e:
            self.logger.error(f"Error in parse_pdf: {str(e)}")
            raise

    def parse_image(
        self,
        image_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        include_layout_blocks: bool = False,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Parse image document using MinerU 2.0

        Note: MinerU 2.0 natively supports .png, .jpeg, .jpg formats.
        Other formats (.bmp, .tiff, .tif, etc.) will be automatically converted to .png.

        Args:
            image_path: Path to the image file
            output_dir: Output directory path
            lang: Document language for OCR optimization
            include_layout_blocks: Keep MinerU v2 page-level layout blocks
                such as headers and page numbers.
            **kwargs: Additional parameters for mineru command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        try:
            # Convert to Path object for easier handling
            image_path = Path(image_path)
            if not image_path.exists():
                raise FileNotFoundError(f"Image file does not exist: {image_path}")

            # Supported image formats by MinerU 2.0
            mineru_supported_formats = {".png", ".jpeg", ".jpg"}

            # All supported image formats (including those we can convert)
            all_supported_formats = {
                ".png",
                ".jpeg",
                ".jpg",
                ".bmp",
                ".tiff",
                ".tif",
                ".gif",
                ".webp",
            }

            ext = image_path.suffix.lower()
            if ext not in all_supported_formats:
                raise ValueError(
                    f"Unsupported image format: {ext}. Supported formats: {', '.join(all_supported_formats)}"
                )

            # Determine the actual image file to process
            actual_image_path = image_path
            temp_converted_file = None

            # If format is not natively supported by MinerU, convert it
            if ext not in mineru_supported_formats:
                self.logger.info(
                    f"Converting {ext} image to PNG for MinerU compatibility..."
                )

                try:
                    from PIL import Image
                except ImportError:
                    raise RuntimeError(
                        "PIL/Pillow is required for image format conversion. "
                        "Please install it using: pip install Pillow"
                    )

                # Create temporary directory for conversion
                temp_dir = Path(tempfile.mkdtemp())
                temp_converted_file = temp_dir / f"{image_path.stem}_converted.png"

                try:
                    # Open and convert image
                    with Image.open(image_path) as img:
                        img = self._prepare_image_for_mineru(img)

                        # Save as PNG
                        img.save(temp_converted_file, "PNG", optimize=True)
                        self.logger.info(
                            f"Successfully converted {image_path.name} to PNG ({temp_converted_file.stat().st_size / 1024:.1f} KB)"
                        )

                        actual_image_path = temp_converted_file

                except Exception as e:
                    if temp_converted_file and temp_converted_file.exists():
                        temp_converted_file.unlink()
                    raise RuntimeError(
                        f"Failed to convert image {image_path.name}: {str(e)}"
                    )

            # Prepare output directory — use unique subdirectory to prevent
            # same-name file collisions when output_dir is shared (#51)
            if output_dir:
                base_output_dir = self._unique_output_dir(output_dir, image_path)
            else:
                base_output_dir = image_path.parent / "mineru_output"

            base_output_dir.mkdir(parents=True, exist_ok=True)

            mineru_input_path, mineru_output_dir, file_stem, mineru_temp_dir = (
                self._prepare_mineru_paths(
                    actual_image_path, base_output_dir, hash_path=image_path
                )
            )

            try:
                # Run mineru command (images are processed with OCR method)
                self._run_mineru_command(
                    input_path=mineru_input_path,
                    output_dir=mineru_output_dir,
                    method="ocr",  # Images require OCR method
                    lang=lang,
                    **kwargs,
                )

                self._copy_mineru_output_tree(mineru_output_dir, base_output_dir)

                # Read the generated output files
                content_list, _ = self._read_output_files(
                    base_output_dir,
                    file_stem,
                    method="ocr",
                    include_layout_blocks=include_layout_blocks,
                )
                return content_list

            except MineruExecutionError:
                raise

            finally:
                self._cleanup_mineru_temp_dir(mineru_temp_dir)

                # Clean up temporary converted file if it was created
                if temp_converted_file and temp_converted_file.exists():
                    try:
                        temp_converted_file.unlink()
                        temp_converted_file.parent.rmdir()  # Remove temp directory if empty
                    except Exception:
                        pass  # Ignore cleanup errors

        except Exception as e:
            self.logger.error(f"Error in parse_image: {str(e)}")
            raise

    def parse_office_doc(
        self,
        doc_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Parse office document by first converting to PDF, then parsing with MinerU 2.0

        Note: This method requires LibreOffice to be installed separately for PDF conversion.
        MinerU 2.0 no longer includes built-in Office document conversion.

        Supported formats: .doc, .docx, .ppt, .pptx, .xls, .xlsx

        Args:
            doc_path: Path to the document file (.doc, .docx, .ppt, .pptx, .xls, .xlsx)
            output_dir: Output directory path
            lang: Document language for OCR optimization
            **kwargs: Additional parameters for mineru command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        try:
            # Convert Office document to PDF using base class method
            pdf_path = self.convert_office_to_pdf(doc_path, output_dir)

            # Parse the converted PDF
            return self.parse_pdf(
                pdf_path=pdf_path, output_dir=output_dir, lang=lang, **kwargs
            )

        except Exception as e:
            self.logger.error(f"Error in parse_office_doc: {str(e)}")
            raise

    def parse_document(
        self,
        file_path: Union[str, Path],
        method: str = "auto",
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Parse document using MinerU 2.0 based on file extension

        Args:
            file_path: Path to the file to be parsed
            method: Parsing method (auto, txt, ocr)
            output_dir: Output directory path
            lang: Document language for OCR optimization
            **kwargs: Additional parameters for mineru command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        # Convert to Path object
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File does not exist: {file_path}")

        # Get file extension
        ext = file_path.suffix.lower()

        # Choose appropriate parser based on file type
        if ext == ".pdf":
            return self.parse_pdf(file_path, output_dir, method, lang, **kwargs)
        elif ext in self.IMAGE_FORMATS:
            return self.parse_image(file_path, output_dir, lang, **kwargs)
        elif ext in self.OFFICE_FORMATS:
            self.logger.warning(
                f"Warning: Office document detected ({ext}). "
                f"MinerU 2.0 requires conversion to PDF first."
            )
            return self.parse_office_doc(file_path, output_dir, lang, **kwargs)
        elif ext in self.TEXT_FORMATS:
            return self.parse_text_file(file_path, output_dir, lang, **kwargs)
        else:
            # For unsupported file types, try as PDF
            self.logger.warning(
                f"Warning: Unsupported file extension '{ext}', "
                f"attempting to parse as PDF"
            )
            return self.parse_pdf(file_path, output_dir, method, lang, **kwargs)

    def check_installation(self) -> bool:
        """
        Check if MinerU 2.0 is properly installed

        Returns:
            bool: True if installation is valid, False otherwise
        """
        try:
            # Prepare subprocess parameters to hide console window on Windows
            subprocess_kwargs = {
                "capture_output": True,
                "text": True,
                "check": True,
                "encoding": "utf-8",
                "errors": "ignore",
            }

            # Hide console window on Windows
            if _IS_WINDOWS:
                subprocess_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

            result = subprocess.run(["mineru", "--version"], **subprocess_kwargs)
            self.logger.debug(f"MinerU version: {result.stdout.strip()}")
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            self.logger.debug(
                "MinerU 2.0 is not properly installed. "
                "Please install it using: pip install -U 'mineru[core]'"
            )
            return False


class DoclingParser(Parser):
    """
    Docling document parsing utility class.

    Specialized in parsing Office documents and HTML files, converting the content
    into structured data and generating markdown and JSON output.

    Backed by the Docling Python API (`docling.document_converter.DocumentConverter`)
    to avoid subprocess overhead and re-initialization of Docling's deep-learning
    models on every call. A `DocumentConverter` instance is built lazily on first
    use and cached per pipeline-option combination so that subsequent parses
    against the same configuration reuse already-loaded models.

    Compatibility changes vs. earlier CLI-subprocess implementation
    ----------------------------------------------------------------
    - `check_installation()` now returns True iff the Docling Python package
      can be imported (`docling.document_converter.DocumentConverter`). The
      previous behavior of probing the `docling` CLI executable on PATH is
      gone; environments that ship the CLI without the importable package
      (or vice versa) will see a different result than before.
    - The legacy `env={...}` kwarg is still accepted for source-level
      compatibility but is **ignored**: the Python API does not run a
      subprocess, so per-call environment overrides no longer take effect.
      Callers needing model-cache, proxy, or CUDA configuration should set
      the corresponding environment variables in the parent process before
      instantiating `DoclingParser`, or configure Docling directly via
      `_get_converter` kwargs (`artifacts_path`, `table_mode`, ...).
    - JSON and Markdown artifacts are still written to
      `<output_dir>/<file_stem>/docling/` for backward compatibility, but
      they are produced by Docling's `export_to_dict()` /
      `export_to_markdown()` rather than by the CLI's serializer; expect the
      same logical content but not byte-identical files (key ordering,
      whitespace, optional fields may differ).

    Concurrency
    -----------
    The internal converter cache is guarded by a lock so that a single
    `DoclingParser` instance can be safely shared across threads without
    duplicating Docling model loads on first use.
    """

    # Define Docling-specific formats
    HTML_FORMATS = {".html", ".htm", ".xhtml"}

    def __init__(self) -> None:
        """Initialize DoclingParser"""
        super().__init__()
        # Cache of DocumentConverter instances keyed by pipeline-option tuple,
        # so that loaded layout/OCR/table models are reused across calls.
        # The lock guards concurrent first-use from creating duplicate
        # converters (and re-loading models) when the same DoclingParser
        # instance is shared across threads.
        self._converter_cache: Dict[Tuple, Any] = {}
        self._converter_cache_lock = threading.Lock()

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[str] = None,
        method: str = "auto",
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Parse PDF document using Docling

        Args:
            pdf_path: Path to the PDF file
            output_dir: Output directory path
            method: Parsing method (auto, txt, ocr)
            lang: Document language for OCR optimization
            **kwargs: Additional parameters for docling command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        try:
            # Convert to Path object for easier handling
            pdf_path = Path(pdf_path)
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")

            name_without_suff = pdf_path.stem

            # Prepare output directory — use unique subdirectory to prevent
            # same-name file collisions when output_dir is shared (#51)
            if output_dir:
                base_output_dir = self._unique_output_dir(output_dir, pdf_path)
            else:
                base_output_dir = pdf_path.parent / "docling_output"

            base_output_dir.mkdir(parents=True, exist_ok=True)

            # Parse via the Docling Python API and convert directly from the
            # in-memory dict, bypassing the JSON disk round-trip.
            doc_dict = self._run_docling_python(
                input_path=pdf_path,
                output_dir=base_output_dir,
                file_stem=name_without_suff,
                **kwargs,
            )
            file_subdir = base_output_dir / name_without_suff / "docling"
            content_list = self.read_from_block_recursive(
                doc_dict["body"], "body", file_subdir, 0, "0", doc_dict
            )
            return content_list

        except Exception as e:
            self.logger.error(f"Error in parse_pdf: {str(e)}")
            raise

    def parse_document(
        self,
        file_path: Union[str, Path],
        method: str = "auto",
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Parse document using Docling based on file extension

        Args:
            file_path: Path to the file to be parsed or URL
            method: Parsing method
            output_dir: Output directory path
            lang: Document language for optimization
            **kwargs: Additional parameters for docling command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        downloaded_temp_file = None

        try:
            # Check if input is a URL
            if self._is_url(file_path):
                file_path = self._download_file(file_path)
                downloaded_temp_file = file_path

            # Convert to Path object
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"File does not exist: {file_path}")

            # Get file extension
            ext = file_path.suffix.lower()

            # Choose appropriate parser based on file type
            if ext == ".pdf":
                return self.parse_pdf(file_path, output_dir, method, lang, **kwargs)
            elif ext in self.OFFICE_FORMATS:
                return self.parse_office_doc(file_path, output_dir, lang, **kwargs)
            elif ext in self.HTML_FORMATS:
                return self.parse_html(file_path, output_dir, lang, **kwargs)
            else:
                raise ValueError(
                    f"Unsupported file format: {ext}. "
                    f"Docling only supports PDF files, Office formats ({', '.join(self.OFFICE_FORMATS)}) "
                    f"and HTML formats ({', '.join(self.HTML_FORMATS)})"
                )
        finally:
            # Clean up temporary file if we downloaded one
            if downloaded_temp_file and downloaded_temp_file.exists():
                try:
                    downloaded_temp_file.unlink()
                    self.logger.debug(f"Removed temporary file: {downloaded_temp_file}")
                except Exception as e:
                    self.logger.warning(
                        f"Failed to remove temporary file {downloaded_temp_file}: {e}"
                    )

    def _get_converter(self, **kwargs) -> Any:
        """
        Lazily build and cache a `DocumentConverter` configured from kwargs.

        Caches one converter per distinct pipeline-option tuple so that Docling's
        layout, OCR, and TableFormer models are loaded only once per process for
        a given configuration, drastically reducing per-document latency on
        multi-document workloads.

        Recognized kwargs (all optional):
            table_mode (str): "fast" (default) or "accurate" – TableFormer mode.
            tables (bool): Enable table structure recognition (default: True).
            allow_ocr (bool): Enable OCR on scanned content (default: True).
            artifacts_path (str): Path to a custom Docling models directory.
        """
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            TableFormerMode,
        )

        table_mode = str(kwargs.get("table_mode", "fast")).lower()
        do_tables = bool(kwargs.get("tables", True))
        do_ocr = bool(kwargs.get("allow_ocr", True))
        artifacts_path = kwargs.get("artifacts_path")

        cache_key = (table_mode, do_tables, do_ocr, artifacts_path)
        # Fast path: snapshot read outside the lock (dict reads are atomic in
        # CPython for hashable keys) so the common cache-hit case stays
        # contention-free.
        cached = self._converter_cache.get(cache_key)
        if cached is not None:
            return cached

        pipeline_options = PdfPipelineOptions()
        if hasattr(pipeline_options, "do_ocr"):
            pipeline_options.do_ocr = do_ocr
        if hasattr(pipeline_options, "do_table_structure"):
            pipeline_options.do_table_structure = do_tables
        if hasattr(pipeline_options, "table_structure_options"):
            try:
                pipeline_options.table_structure_options.mode = (
                    TableFormerMode.ACCURATE
                    if table_mode == "accurate"
                    else TableFormerMode.FAST
                )
            except Exception as e:  # pragma: no cover - defensive
                self.logger.debug(f"Could not set TableFormer mode '{table_mode}': {e}")
        if artifacts_path and hasattr(pipeline_options, "artifacts_path"):
            pipeline_options.artifacts_path = artifacts_path

        # Ask Docling to embed picture bytes in the exported dict so that
        # `read_from_block` can extract them from `block["image"]["uri"]`
        # without a second pass over the source document.
        if hasattr(pipeline_options, "generate_picture_images"):
            pipeline_options.generate_picture_images = True
        if hasattr(pipeline_options, "images_scale"):
            pipeline_options.images_scale = 2.0

        # Slow path: serialize converter construction so that concurrent
        # first-use against the same cache_key doesn't load Docling's models
        # twice. We re-check the cache under the lock to avoid a double build
        # when two threads race past the fast-path check above.
        with self._converter_cache_lock:
            cached = self._converter_cache.get(cache_key)
            if cached is not None:
                return cached
            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
                }
            )
            self._converter_cache[cache_key] = converter
            return converter

    def _run_docling_python(
        self,
        input_path: Union[str, Path],
        output_dir: Union[str, Path],
        file_stem: str,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Parse `input_path` through the Docling Python API and return the
        exported document dict.

        Replaces the legacy `_run_docling_command` path that shelled out to the
        `docling` CLI. JSON and Markdown artifacts are still written to
        `<output_dir>/<file_stem>/docling/` for backward compatibility, but the
        document dict is also fed directly to `read_from_block_recursive`
        without an intermediate disk round-trip.

        Args:
            input_path: Source document.
            output_dir: Base output directory (a `<file_stem>/docling`
                subdirectory will be created inside it).
            file_stem: File name without extension, used for the subdirectory
                and the output artifact filenames.
            **kwargs: Forwarded to `_get_converter`. The legacy `env` kwarg is
                still accepted for backward compatibility but has no effect
                under the Python API.

        Returns:
            The Docling document exported via `export_to_dict()`.
        """
        file_output_dir = Path(output_dir) / file_stem / "docling"
        file_output_dir.mkdir(parents=True, exist_ok=True)

        # The legacy CLI path accepted an `env` mapping. Validate it for type
        # compatibility but otherwise drop it: the Python API does not need
        # subprocess environment overrides.
        custom_env = kwargs.pop("env", None)
        if custom_env is not None:
            if not isinstance(custom_env, dict):
                raise TypeError(
                    f"env must be a dictionary, got {type(custom_env).__name__}"
                )
            for k, v in custom_env.items():
                if not isinstance(k, str) or not isinstance(v, str):
                    raise TypeError("env keys and values must be strings")
            self.logger.debug(
                "DoclingParser: 'env' kwarg accepted for backward compatibility "
                "but ignored by the Python API path."
            )

        try:
            converter = self._get_converter(**kwargs)
        except ImportError as e:
            raise RuntimeError(
                "Docling Python API is not available. Install it with: "
                "pip install docling"
            ) from e

        try:
            result = converter.convert(str(input_path))
        except Exception as e:
            self.logger.error(f"Error running Docling Python API on {input_path}: {e}")
            raise

        doc = result.document
        try:
            doc_dict = doc.export_to_dict()
        except Exception as e:
            self.logger.error(f"Failed to export Docling document to dict: {e}")
            raise

        # Persist JSON + Markdown artifacts on disk to preserve the file layout
        # produced by the previous CLI-based implementation. Failures here are
        # logged but do not abort parsing, since callers only require the
        # in-memory dict.
        json_path = file_output_dir / f"{file_stem}.json"
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(doc_dict, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.warning(f"Could not write Docling JSON to {json_path}: {e}")

        md_path = file_output_dir / f"{file_stem}.md"
        try:
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(doc.export_to_markdown())
        except Exception as e:
            self.logger.warning(f"Could not write Docling Markdown to {md_path}: {e}")

        self.logger.info(
            f"Docling Python API parse completed for {Path(input_path).name}"
        )
        return doc_dict

    def read_from_block_recursive(
        self,
        block,
        type: str,
        output_dir: Path,
        cnt: int,
        num: str,
        docling_content: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        content_list = []
        if not block.get("children"):
            cnt += 1
            content_list.append(self.read_from_block(block, type, output_dir, cnt, num))
        else:
            if type not in ["groups", "body"]:
                cnt += 1
                content_list.append(
                    self.read_from_block(block, type, output_dir, cnt, num)
                )
            members = block["children"]
            for member in members:
                cnt += 1
                member_tag = member["$ref"]
                # JSON References follow the form "#/<type>/<index>" (e.g. "#/body/0")
                ref_parts = member_tag.split("/")
                if len(ref_parts) < 3:
                    self.logger.warning(
                        f"Unexpected $ref format (expected #/<type>/<index>): {member_tag!r}"
                    )
                    continue
                member_type = ref_parts[1]
                member_num = ref_parts[2]
                try:
                    member_block = docling_content[member_type][int(member_num)]
                except (KeyError, ValueError, IndexError) as e:
                    self.logger.warning(f"Could not resolve $ref {member_tag!r}: {e}")
                    continue
                content_list.extend(
                    self.read_from_block_recursive(
                        member_block,
                        member_type,
                        output_dir,
                        cnt,
                        member_num,
                        docling_content,
                    )
                )
        return content_list

    def read_from_block(
        self, block, type: str, output_dir: Path, cnt: int, num: str
    ) -> Dict[str, Any]:
        if type == "texts":
            if block["label"] == "formula":
                return {
                    "type": "equation",
                    "img_path": "",
                    "text": block["orig"],
                    "text_format": "unknown",
                    "page_idx": cnt // 10,
                }
            else:
                return {
                    "type": "text",
                    "text": block["orig"],
                    "page_idx": cnt // 10,
                }
        elif type == "pictures":
            try:
                base64_uri = block["image"]["uri"]
                # base64 data URIs have the form "data:<mime>;base64,<data>"
                # but some exporters may omit the prefix
                parts = base64_uri.split(",", 1)
                base64_str = parts[1] if len(parts) == 2 else parts[0]
                # Create images directory within the docling subdirectory
                image_dir = output_dir / "images"
                image_dir.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
                image_path = image_dir / f"image_{num}.png"
                with open(image_path, "wb") as f:
                    f.write(base64.b64decode(base64_str))
                return {
                    "type": "image",
                    "img_path": str(image_path.resolve()),  # Convert to absolute path
                    "image_caption": block.get("caption", ""),
                    "image_footnote": block.get("footnote", ""),
                    "page_idx": cnt // 10,
                }
            except Exception as e:
                self.logger.warning(f"Failed to process image {num}: {e}")
                return {
                    "type": "text",
                    "text": f"[Image processing failed: {block.get('caption', '')}]",
                    "page_idx": cnt // 10,
                }
        else:
            try:
                return {
                    "type": "table",
                    "img_path": "",
                    "table_caption": block.get("caption", ""),
                    "table_footnote": block.get("footnote", ""),
                    "table_body": block.get("data", []),
                    "page_idx": cnt // 10,
                }
            except Exception as e:
                self.logger.warning(f"Failed to process table {num}: {e}")
                return {
                    "type": "text",
                    "text": f"[Table processing failed: {block.get('caption', '')}]",
                    "page_idx": cnt // 10,
                }

    def parse_office_doc(
        self,
        doc_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Parse office document directly using Docling

        Supported formats: .doc, .docx, .ppt, .pptx, .xls, .xlsx

        Args:
            doc_path: Path to the document file
            output_dir: Output directory path
            lang: Document language for optimization
            **kwargs: Additional parameters for docling command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        try:
            # Convert to Path object
            doc_path = Path(doc_path)
            if not doc_path.exists():
                raise FileNotFoundError(f"Document file does not exist: {doc_path}")

            if doc_path.suffix.lower() not in self.OFFICE_FORMATS:
                raise ValueError(f"Unsupported office format: {doc_path.suffix}")

            name_without_suff = doc_path.stem

            # Prepare output directory — use unique subdirectory to prevent
            # same-name file collisions when output_dir is shared (#51)
            if output_dir:
                base_output_dir = self._unique_output_dir(output_dir, doc_path)
            else:
                base_output_dir = doc_path.parent / "docling_output"

            base_output_dir.mkdir(parents=True, exist_ok=True)

            doc_dict = self._run_docling_python(
                input_path=doc_path,
                output_dir=base_output_dir,
                file_stem=name_without_suff,
                **kwargs,
            )
            file_subdir = base_output_dir / name_without_suff / "docling"
            content_list = self.read_from_block_recursive(
                doc_dict["body"], "body", file_subdir, 0, "0", doc_dict
            )
            return content_list

        except Exception as e:
            self.logger.error(f"Error in parse_office_doc: {str(e)}")
            raise

    def parse_html(
        self,
        html_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Parse HTML document using Docling

        Supported formats: .html, .htm, .xhtml

        Args:
            html_path: Path to the HTML file
            output_dir: Output directory path
            lang: Document language for optimization
            **kwargs: Additional parameters for docling command

        Returns:
            List[Dict[str, Any]]: List of content blocks
        """
        try:
            # Convert to Path object
            html_path = Path(html_path)
            if not html_path.exists():
                raise FileNotFoundError(f"HTML file does not exist: {html_path}")

            if html_path.suffix.lower() not in self.HTML_FORMATS:
                raise ValueError(f"Unsupported HTML format: {html_path.suffix}")

            name_without_suff = html_path.stem

            # Prepare output directory — use unique subdirectory to prevent
            # same-name file collisions when output_dir is shared (#51)
            if output_dir:
                base_output_dir = self._unique_output_dir(output_dir, html_path)
            else:
                base_output_dir = html_path.parent / "docling_output"

            base_output_dir.mkdir(parents=True, exist_ok=True)

            doc_dict = self._run_docling_python(
                input_path=html_path,
                output_dir=base_output_dir,
                file_stem=name_without_suff,
                **kwargs,
            )
            file_subdir = base_output_dir / name_without_suff / "docling"
            content_list = self.read_from_block_recursive(
                doc_dict["body"], "body", file_subdir, 0, "0", doc_dict
            )
            return content_list

        except Exception as e:
            self.logger.error(f"Error in parse_html: {str(e)}")
            raise

    def check_installation(self) -> bool:
        """
        Check whether the Docling Python package is importable.

        Returns:
            bool: True if `docling.document_converter.DocumentConverter` can be
                imported, False otherwise.

        Note:
            This is a behavior change from the previous CLI-subprocess
            implementation, which probed the `docling` executable on PATH.
            Some environments may have the CLI installed without the Python
            package (or vice versa) and will therefore see a different
            result. The Python-API path is what `parse_pdf`,
            `parse_office_doc`, and `parse_html` actually exercise, so this
            check is now a faithful pre-flight for those entry points.
        """
        try:
            importlib.import_module("docling.document_converter")

            return True
        except ImportError:
            self.logger.debug(
                "Docling Python package is not installed. "
                "Install it with: pip install docling"
            )
            return False


class PaddleOCRParser(Parser):
    """PaddleOCR document parser with optional PDF page rendering support."""

    def __init__(self, default_lang: str = "en") -> None:
        super().__init__()
        self.default_lang = default_lang
        self._ocr_instances: Dict[str, Any] = {}

    def _require_paddleocr(self):
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise ImportError(
                "PaddleOCR parser requires optional dependency `paddleocr`. "
                "Install with `pip install -e '.[paddleocr]'` or "
                "`uv sync --extra paddleocr`. "
                "PaddleOCR also needs `paddlepaddle`; install it from "
                "https://www.paddlepaddle.org.cn/install/quick."
            ) from exc
        return PaddleOCR

    def _get_ocr(self, lang: Optional[str] = None):
        PaddleOCR = self._require_paddleocr()
        language = (lang or self.default_lang).strip() or self.default_lang
        cached = self._ocr_instances.get(language)
        if cached is not None:
            return cached

        init_candidates = [
            {"lang": language, "show_log": False},
            {"lang": language},
            {},
        ]
        last_exception = None
        for candidate_kwargs in init_candidates:
            try:
                ocr = PaddleOCR(**candidate_kwargs)
                self._ocr_instances[language] = ocr
                return ocr
            except Exception as exc:  # pragma: no cover - defensive fallback
                last_exception = exc
                continue

        raise RuntimeError(
            f"Unable to initialize PaddleOCR for language '{language}': {last_exception}"
        )

    def _extract_text_lines(self, result: Any) -> List[str]:
        lines: List[str] = []

        def append_text(text: str) -> None:
            clean_text = text.strip()
            if clean_text:
                lines.append(clean_text)

        if isinstance(result, str):
            append_text(result)
            return lines

        def visit(node: Any) -> None:
            if node is None:
                return

            if hasattr(node, "to_dict"):
                try:
                    visit(node.to_dict())
                    return
                except Exception:
                    pass

            if isinstance(node, dict):
                rec_texts = node.get("rec_texts")
                if isinstance(rec_texts, list):
                    for item in rec_texts:
                        if isinstance(item, str):
                            append_text(item)
                        else:
                            visit(item)

                text_value = node.get("text")
                if isinstance(text_value, str):
                    append_text(text_value)

                texts_value = node.get("texts")
                if isinstance(texts_value, list):
                    for item in texts_value:
                        if isinstance(item, str):
                            append_text(item)
                        else:
                            visit(item)

                # Avoid double-visiting keys we already handled above; this prevents
                # accidental duplication without content-level deduplication.
                for key, value in node.items():
                    if key in {"rec_texts", "text", "texts"}:
                        continue
                    visit(value)
                return

            if isinstance(node, (list, tuple)):
                if node and all(isinstance(item, str) for item in node):
                    for item in node:
                        append_text(item)
                    return

                if (
                    len(node) >= 2
                    and isinstance(node[1], (list, tuple))
                    and len(node[1]) >= 1
                    and isinstance(node[1][0], str)
                ):
                    append_text(node[1][0])
                    return

                if (
                    len(node) >= 1
                    and isinstance(node[0], str)
                    and (len(node) == 1 or isinstance(node[1], (int, float)))
                ):
                    append_text(node[0])
                    return

                for item in node:
                    visit(item)
                return

            if isinstance(node, str):
                append_text(node)
                return

        visit(result)
        return lines

    def _ocr_input(
        self, input_data: Any, lang: Optional[str] = None, cls_enabled: bool = True
    ) -> List[str]:
        ocr = self._get_ocr(lang=lang)

        if hasattr(ocr, "ocr"):
            try:
                result = ocr.ocr(input_data, cls=cls_enabled)
            except TypeError:
                result = ocr.ocr(input_data)
            return self._extract_text_lines(result)

        if hasattr(ocr, "predict"):
            result = ocr.predict(input_data)
            return self._extract_text_lines(result)

        raise RuntimeError(
            "Unsupported PaddleOCR API: expected `ocr` or `predict` method."
        )

    def _extract_pdf_page_inputs(self, pdf_path: Path) -> Iterator[Tuple[int, Any]]:
        try:
            import pypdfium2 as pdfium
        except ImportError as exc:
            raise ImportError(
                "PDF parsing with parser='paddleocr' requires `pypdfium2`. "
                "Install with `pip install -e '.[paddleocr]'` or "
                "`uv sync --extra paddleocr`."
            ) from exc

        pdf = pdfium.PdfDocument(str(pdf_path))
        try:
            total_pages = len(pdf)
            for page_idx in range(total_pages):
                page = pdf[page_idx]
                try:
                    rendered = page.render(scale=2.0)
                    if hasattr(rendered, "to_pil"):
                        yield (page_idx, rendered.to_pil())
                    elif hasattr(rendered, "to_numpy"):
                        yield (page_idx, rendered.to_numpy())
                    else:
                        raise RuntimeError(
                            "Unsupported rendered page format from pypdfium2."
                        )
                finally:
                    if hasattr(page, "close"):
                        page.close()
        finally:
            if hasattr(pdf, "close"):
                pdf.close()

    def _ocr_rendered_page(
        self, rendered_page: Any, lang: Optional[str] = None, cls_enabled: bool = True
    ) -> List[str]:
        if hasattr(rendered_page, "save"):
            temp_image_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp:
                    temp_image_path = Path(temp.name)
                rendered_page.save(temp_image_path)
                return self._ocr_input(
                    str(temp_image_path), lang=lang, cls_enabled=cls_enabled
                )
            finally:
                if temp_image_path is not None and temp_image_path.exists():
                    try:
                        temp_image_path.unlink()
                    except Exception:
                        pass

        return self._ocr_input(rendered_page, lang=lang, cls_enabled=cls_enabled)

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[str] = None,
        method: str = "auto",
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        del output_dir, method
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")

        cls_enabled = kwargs.get("cls", True)
        content_list: List[Dict[str, Any]] = []
        page_inputs = self._extract_pdf_page_inputs(pdf_path)
        try:
            for page_idx, rendered_page in page_inputs:
                page_lines = self._ocr_rendered_page(
                    rendered_page, lang=lang, cls_enabled=cls_enabled
                )
                for text in page_lines:
                    content_list.append(
                        {"type": "text", "text": text, "page_idx": int(page_idx)}
                    )
        finally:
            # Ensure we promptly release PDF handles even if OCR fails mid-stream.
            close = getattr(page_inputs, "close", None)
            if callable(close):
                close()
        return content_list

    def parse_image(
        self,
        image_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        del output_dir
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file does not exist: {image_path}")

        ext = image_path.suffix.lower()
        if ext not in self.IMAGE_FORMATS:
            raise ValueError(
                f"Unsupported image format: {ext}. Supported formats: {', '.join(sorted(self.IMAGE_FORMATS))}"
            )

        cls_enabled = kwargs.get("cls", True)
        page_idx = int(kwargs.get("page_idx", 0))
        text_lines = self._ocr_input(
            str(image_path), lang=lang, cls_enabled=cls_enabled
        )
        return [
            {"type": "text", "text": text, "page_idx": page_idx} for text in text_lines
        ]

    def parse_office_doc(
        self,
        doc_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        pdf_path = self.convert_office_to_pdf(doc_path, output_dir)
        return self.parse_pdf(
            pdf_path=pdf_path, output_dir=output_dir, lang=lang, **kwargs
        )

    def parse_document(
        self,
        file_path: Union[str, Path],
        method: str = "auto",
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        del method
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File does not exist: {file_path}")

        ext = file_path.suffix.lower()
        if ext == ".pdf":
            return self.parse_pdf(file_path, output_dir, lang=lang, **kwargs)
        if ext in self.IMAGE_FORMATS:
            return self.parse_image(file_path, output_dir, lang=lang, **kwargs)
        if ext in self.OFFICE_FORMATS:
            return self.parse_office_doc(file_path, output_dir, lang=lang, **kwargs)
        if ext in self.TEXT_FORMATS:
            return self.parse_text_file(file_path, output_dir, lang=lang, **kwargs)

        raise ValueError(
            f"Unsupported file format: {ext}. "
            "PaddleOCR parser supports PDF, image, office, and text formats."
        )

    def check_installation(self) -> bool:
        try:
            self._require_paddleocr()
            return True
        except ImportError:
            return False


def _normalize_parser_name(name: str) -> str:
    """Normalize and validate a parser name for registry APIs."""
    if not isinstance(name, str):
        raise TypeError(
            f"parser name must be a non-empty string, got {type(name).__name__}"
        )
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("parser name must be a non-empty string")
    return normalized


# Custom parser registry for Bring-Your-Own-Parser support (see #151)
_CUSTOM_PARSERS: Dict[str, type] = {}


def register_parser(name: str, parser_class: type) -> None:
    """Register a custom parser class for use with DMSUsingRAG.

    This enables the Bring-Your-Own-Parser pattern: users can integrate
    any document parser (e.g., Marker, Unstructured, Surya) by subclassing
    ``Parser`` and registering it here.

    Args:
        name: Unique identifier for the parser (e.g., "marker", "surya").
              Must not collide with built-in names ("mineru", "docling", "paddleocr").
        parser_class: A subclass of ``Parser`` that implements at least
                      ``parse_document``, ``check_installation``, and
                      optionally ``parse_pdf``, ``parse_image``, ``parse_office_doc``.

    Raises:
        TypeError: If *parser_class* is not a subclass of ``Parser``.
        ValueError: If *name* collides with a built-in parser name.

    Example::

        from src.ingestion.loader import Parser, register_parser

        class MarkerParser(Parser):
            def check_installation(self) -> bool:
                try:
                    import marker
                    return True
                except ImportError:
                    return False

            def parse_pdf(self, pdf_path, output_dir="./output", method="auto", **kw):
                import marker
                # ... your implementation ...
                return content_list

            def parse_document(self, file_path, output_dir="./output", method="auto", **kw):
                return self.parse_pdf(pdf_path=file_path, output_dir=output_dir, method=method, **kw)

        register_parser("marker", MarkerParser)
    """
    normalized_name = _normalize_parser_name(name)
    if not isinstance(parser_class, type) or not issubclass(parser_class, Parser):
        raise TypeError(
            f"parser_class must be a subclass of Parser, got {parser_class!r}"
        )
    _BUILTIN_NAMES = {"mineru", "docling", "paddleocr"}
    if normalized_name in _BUILTIN_NAMES:
        raise ValueError(
            f"Cannot override built-in parser '{normalized_name}'. "
            f"Choose a different name for your custom parser."
        )
    _CUSTOM_PARSERS[normalized_name] = parser_class
    Parser.logger.info(
        "Registered custom parser: '%s' -> %s", normalized_name, parser_class.__name__
    )


def unregister_parser(name: str) -> None:
    """Remove a previously registered custom parser.

    Args:
        name: The parser name to remove.

    Raises:
        TypeError: If *name* is not a string.
        ValueError: If *name* is empty or only whitespace.
        KeyError: If no custom parser with that name is registered.
    """
    normalized_name = _normalize_parser_name(name)
    if normalized_name not in _CUSTOM_PARSERS:
        raise KeyError(f"No custom parser registered with name '{normalized_name}'")
    del _CUSTOM_PARSERS[normalized_name]
    Parser.logger.info("Unregistered custom parser: '%s'", normalized_name)


def list_parsers() -> Dict[str, str]:
    """Return a mapping of all available parser names to their class names.

    Returns:
        Dict mapping parser name to the fully-qualified class name.
        Includes both built-in and custom parsers.
    """
    result: Dict[str, str] = {
        "mineru": "MineruParser",
        "docling": "DoclingParser",
        "paddleocr": "PaddleOCRParser",
    }
    for name, cls in _CUSTOM_PARSERS.items():
        result[name] = cls.__name__
    return result


SUPPORTED_PARSERS = ("mineru", "docling", "paddleocr")


def get_supported_parsers() -> tuple:
    """Return all supported parser names including custom registered parsers."""
    return SUPPORTED_PARSERS + tuple(_CUSTOM_PARSERS.keys())


def get_parser(parser_type: str) -> Parser:
    """Get a parser instance by name.

    Checks built-in parsers first, then falls back to the custom parser
    registry populated via :func:`register_parser`.

    Args:
        parser_type: Parser name (e.g., "mineru", "docling", "paddleocr",
                     or any custom registered name).

    Returns:
        An instance of the requested parser.

    Raises:
        ValueError: If the parser name is not recognized.
    """
    parser_name = (parser_type or "mineru").strip().lower()
    if parser_name == "mineru":
        return MineruParser()
    if parser_name == "docling":
        return DoclingParser()
    if parser_name == "paddleocr":
        return PaddleOCRParser()
    # Check custom parser registry
    if parser_name in _CUSTOM_PARSERS:
        return _CUSTOM_PARSERS[parser_name]()
    raise ValueError(
        f"Unsupported parser type: {parser_type}. "
        f"Supported parsers: {', '.join(get_supported_parsers())}"
    )


def main():
    """
    Main function to run the document parser from command line
    """
    parser = argparse.ArgumentParser(
        description="Parse documents using MinerU 2.0, Docling, or PaddleOCR"
    )
    parser.add_argument("file_path", help="Path to the document to parse")
    parser.add_argument("--output", "-o", help="Output directory path")
    parser.add_argument(
        "--method",
        "-m",
        choices=["auto", "txt", "ocr"],
        default="auto",
        help="Parsing method (auto, txt, ocr)",
    )
    parser.add_argument(
        "--lang",
        "-l",
        help="Document language for OCR optimization (e.g., ch, en, ja)",
    )
    parser.add_argument(
        "--backend",
        "-b",
        choices=[
            "pipeline",
            "hybrid-auto-engine",
            "hybrid-http-client",
            "vlm-auto-engine",
            "vlm-http-client",
        ],
        default="pipeline",
        help="Parsing backend",
    )
    parser.add_argument(
        "--device",
        "-d",
        help="Inference device (e.g., cpu, cuda, cuda:0, npu, mps)",
    )
    parser.add_argument(
        "--source",
        choices=["huggingface", "modelscope", "local"],
        default="huggingface",
        help="Model source",
    )
    parser.add_argument(
        "--no-formula",
        action="store_true",
        help="Disable formula parsing",
    )
    parser.add_argument(
        "--no-table",
        action="store_true",
        help="Disable table parsing",
    )
    parser.add_argument(
        "--stats", action="store_true", help="Display content statistics"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check parser installation",
    )
    parser.add_argument(
        "--parser",
        default="mineru",
        help=(
            "Parser selection. Built-ins: mineru, docling, paddleocr. "
            "Custom parsers registered via register_parser() in the same "
            "Python process are also accepted when you integrate DMSUsingRAG "
            "as a library. The standalone CLI itself only sees parsers that "
            "have already been registered in this process."
        ),
    )
    parser.add_argument(
        "--vlm_url",
        help="When the backend is `vlm-http-client`, you need to specify the server_url, for example:`http://127.0.0.1:30000`",
    )

    args = parser.parse_args()

    # Check installation if requested
    if args.check:
        doc_parser = get_parser(args.parser)
        if doc_parser.check_installation():
            print(f"✅ {args.parser.title()} is properly installed")
            return 0
        else:
            print(f"❌ {args.parser.title()} installation check failed")
            return 1

    try:
        # Parse the document
        doc_parser = get_parser(args.parser)
        content_list = doc_parser.parse_document(
            file_path=args.file_path,
            method=args.method,
            output_dir=args.output,
            lang=args.lang,
            backend=args.backend,
            device=args.device,
            source=args.source,
            formula=not args.no_formula,
            table=not args.no_table,
            vlm_url=args.vlm_url,
        )

        print(f"✅ Successfully parsed: {args.file_path}")
        print(f"📊 Extracted {len(content_list)} content blocks")

        # Display statistics if requested
        if args.stats:
            print("\n📈 Document Statistics:")
            print(f"Total content blocks: {len(content_list)}")

            # Count different types of content
            content_types = {}
            for item in content_list:
                if isinstance(item, dict):
                    content_type = item.get("type", "unknown")
                    content_types[content_type] = content_types.get(content_type, 0) + 1

            if content_types:
                print("\n📋 Content Type Distribution:")
                for content_type, count in sorted(content_types.items()):
                    print(f"  • {content_type}: {count}")

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())


# === Batch Parser & Mixin ===

@dataclass
class BatchProcessingResult:
    """Result of batch processing operation"""

    successful_files: List[str]
    failed_files: List[str]
    total_files: int
    processing_time: float
    errors: Dict[str, str]
    output_dir: str
    dry_run: bool = False
    skipped_files: List[str] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        """Calculate success rate as percentage"""
        if self.total_files == 0:
            return 0.0
        completed_files = len(self.successful_files) + len(self.skipped_files)
        return (completed_files / self.total_files) * 100

    def summary(self) -> str:
        """Generate a summary of the batch processing results"""
        return (
            f"Batch Processing Summary:\n"
            f"  Total files: {self.total_files}\n"
            f"  Successful: {len(self.successful_files)}\n"
            f"  Failed: {len(self.failed_files)}\n"
            f"  Skipped: {len(self.skipped_files)}\n"
            f"  Success rate: {self.success_rate:.1f}%\n"
            f"  Processing time: {self.processing_time:.2f} seconds\n"
            f"  Output directory: {self.output_dir}\n"
            f"  Dry run: {self.dry_run}"
        )


class BatchParser:
    """
    Batch document parser with parallel processing capabilities

    Supports processing multiple documents concurrently with progress tracking
    and comprehensive error handling.
    """

    def __init__(
        self,
        parser_type: str = "mineru",
        max_workers: int = 4,
        show_progress: bool = True,
        timeout_per_file: int = 300,
        skip_installation_check: bool = False,
    ):
        """
        Initialize batch parser

        Args:
            parser_type: Type of parser to use ("mineru", "docling", or "paddleocr")
            max_workers: Maximum number of parallel workers
            show_progress: Whether to show progress bars
            timeout_per_file: Timeout in seconds for each file
            skip_installation_check: Skip parser installation check (useful for testing)
        """
        self.parser_type = parser_type
        self.max_workers = max_workers
        self.show_progress = show_progress
        self.timeout_per_file = timeout_per_file
        self.logger = logging.getLogger(__name__)

        # Initialize parser
        try:
            self.parser = get_parser(parser_type)
        except ValueError as exc:
            raise ValueError(f"Unsupported parser type: {parser_type}") from exc

        # Check parser installation (optional)
        if not skip_installation_check:
            if not self.parser.check_installation():
                self.logger.warning(
                    f"{parser_type.title()} parser installation check failed. "
                    f"This may be due to package conflicts. "
                    f"Use skip_installation_check=True to bypass this check."
                )
                # Don't raise an error, just warn - the parser might still work

    def get_supported_extensions(self) -> List[str]:
        """Get list of supported file extensions"""
        return list(
            self.parser.OFFICE_FORMATS
            | self.parser.IMAGE_FORMATS
            | self.parser.TEXT_FORMATS
            | {".pdf"}
        )

    def filter_supported_files(
        self, file_paths: List[str], recursive: bool = True
    ) -> List[str]:
        """
        Filter file paths to only include supported file types

        Args:
            file_paths: List of file paths or directories
            recursive: Whether to search directories recursively

        Returns:
            List of supported file paths
        """
        supported_extensions = set(self.get_supported_extensions())
        supported_files = []
        seen_files = set()

        def add_supported_file(file_path: Path) -> None:
            resolved_path = str(file_path.resolve())
            if resolved_path not in seen_files:
                seen_files.add(resolved_path)
                supported_files.append(str(file_path))

        for path_str in file_paths:
            path = Path(path_str)

            if path.is_file():
                if path.suffix.lower() in supported_extensions:
                    add_supported_file(path)
                else:
                    self.logger.warning(f"Unsupported file type: {path}")

            elif path.is_dir():
                if recursive:
                    # Recursively find all files
                    for file_path in path.rglob("*"):
                        if (
                            file_path.is_file()
                            and file_path.suffix.lower() in supported_extensions
                        ):
                            add_supported_file(file_path)
                else:
                    # Only files in the directory (not subdirectories)
                    for file_path in path.glob("*"):
                        if (
                            file_path.is_file()
                            and file_path.suffix.lower() in supported_extensions
                        ):
                            add_supported_file(file_path)

            else:
                self.logger.warning(f"Path does not exist: {path}")

        return supported_files

    def process_single_file(
        self, file_path: str, output_dir: str, parse_method: str = "auto", **kwargs
    ) -> Tuple[bool, str, Optional[str]]:
        """
        Process a single file

        Args:
            file_path: Path to the file to process
            output_dir: Output directory
            parse_method: Parsing method
            **kwargs: Additional parser arguments

        Returns:
            Tuple of (success, file_path, error_message)
        """
        try:
            start_time = time.time()

            # Create a deterministic, file-specific output directory. The path
            # suffix prevents two inputs with the same name from sharing parser
            # artifacts when a batch output directory is reused.
            file_output_dir = self._file_output_dir(output_dir, file_path)
            file_output_dir.mkdir(parents=True, exist_ok=True)

            # Parse the document
            content_list = self.parser.parse_document(
                file_path=file_path,
                output_dir=str(file_output_dir),
                method=parse_method,
                **kwargs,
            )

            processing_time = time.time() - start_time

            self.logger.info(
                f"Successfully processed {file_path} "
                f"({len(content_list)} content blocks, {processing_time:.2f}s)"
            )

            return True, file_path, None

        except Exception as e:
            error_msg = f"Failed to process {file_path}: {str(e)}"
            self.logger.error(error_msg)
            return False, file_path, error_msg

    @staticmethod
    def _file_output_dir(output_dir: str, file_path: str) -> Path:
        """Return a deterministic output directory unique to ``file_path``.

        The basename remains readable while a short hash of the resolved path
        provides isolation for files with the same stem. This mirrors the
        collision-avoidance convention used by the built-in parsers.
        """
        resolved_path = Path(file_path).resolve()
        path_hash = hashlib.md5(str(resolved_path).encode("utf-8")).hexdigest()[:8]
        return Path(output_dir) / f"{resolved_path.stem}_{path_hash}"

    @staticmethod
    def _manifest_path(output_dir: str) -> Path:
        """Return the incremental processing manifest path."""
        return Path(output_dir) / ".dms_using_rag_batch_manifest.json"

    def _load_incremental_manifest(
        self, output_dir: str
    ) -> Dict[str, Dict[str, object]]:
        """Load incremental processing metadata."""
        manifest_path = self._manifest_path(output_dir)
        if not manifest_path.exists():
            return {}

        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.logger.warning(
                f"Could not read incremental manifest {manifest_path}: {exc}"
            )
            return {}

        if not isinstance(data, dict):
            self.logger.warning(
                f"Ignoring invalid incremental manifest {manifest_path}: expected object"
            )
            return {}

        files = data.get("files", {})
        return files if isinstance(files, dict) else {}

    def _save_incremental_manifest(
        self, output_dir: str, manifest: Dict[str, Dict[str, object]]
    ) -> None:
        """Persist incremental processing metadata atomically."""
        manifest_path = self._manifest_path(output_dir)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": time.time(),
            "files": manifest,
        }
        # Write to a uniquely named temp file in the same directory before the
        # atomic replace. A fixed ".tmp" name would let two concurrent batches
        # writing to the same output_dir clobber each other's half-written temp.
        fd, temp_name = tempfile.mkstemp(
            dir=str(manifest_path.parent),
            prefix=".dms_using_rag_batch_manifest.",
            suffix=".tmp",
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
                json.dump(payload, temp_file, indent=2, sort_keys=True)
            temp_path.replace(manifest_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _file_metadata(file_path: str) -> Dict[str, object]:
        """Return cheap stat metadata (resolved path, size, mtime) without hashing."""
        path = Path(file_path)
        stat = path.stat()
        return {
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    @staticmethod
    def _compute_md5(file_path: str) -> str:
        """Stream a file and return its md5 hex digest."""
        md5 = hashlib.md5()
        with Path(file_path).open("rb") as file_obj:
            for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
                md5.update(chunk)
        return md5.hexdigest()

    @classmethod
    def _file_signature(cls, file_path: str) -> Dict[str, object]:
        """Return size, mtime, and md5 metadata for change detection."""
        metadata = cls._file_metadata(file_path)
        metadata["md5"] = cls._compute_md5(file_path)
        return metadata

    def _filter_incremental_files(
        self, file_paths: List[str], manifest: Dict[str, Dict[str, object]]
    ) -> Tuple[List[str], List[str], Dict[str, Dict[str, object]]]:
        """Split files into changed and unchanged groups using manifest metadata."""
        files_to_process = []
        skipped_files = []
        signatures = {}

        for file_path in file_paths:
            try:
                metadata = self._file_metadata(file_path)
            except OSError as exc:
                # File vanished or became unreadable between discovery and the
                # incremental scan. Treat it as changed so the normal per-file
                # error path handles it instead of aborting the whole batch.
                self.logger.warning(
                    f"Could not read {file_path} for incremental scan: {exc}"
                )
                files_to_process.append(file_path)
                continue

            manifest_key = metadata["path"]
            previous = manifest.get(manifest_key)

            # Fast path: if size and mtime match a previous run, trust the
            # stored signature and skip re-hashing the file entirely.
            if (
                isinstance(previous, dict)
                and previous.get("size") == metadata["size"]
                and previous.get("mtime_ns") == metadata["mtime_ns"]
                and "md5" in previous
            ):
                signatures[file_path] = previous
                skipped_files.append(file_path)
                continue

            # Metadata differs (or the file is new/unrecorded): hash to build a
            # full signature and compare content.
            try:
                metadata["md5"] = self._compute_md5(file_path)
            except OSError as exc:
                self.logger.warning(
                    f"Could not read {file_path} for incremental scan: {exc}"
                )
                files_to_process.append(file_path)
                continue

            signatures[file_path] = metadata

            if previous == metadata:
                skipped_files.append(file_path)
            else:
                files_to_process.append(file_path)

        return files_to_process, skipped_files, signatures

    def process_batch(
        self,
        file_paths: List[str],
        output_dir: str,
        parse_method: str = "auto",
        recursive: bool = True,
        dry_run: bool = False,
        incremental: bool = False,
        **kwargs,
    ) -> BatchProcessingResult:
        """
        Process multiple files in parallel

        Args:
            file_paths: List of file paths or directories to process
            output_dir: Base output directory
            parse_method: Parsing method for all files
            recursive: Whether to search directories recursively
            dry_run: When True, only list files without processing them
            incremental: When True, skip files whose size, mtime, and md5 match
                the previous successful batch run in output_dir
            **kwargs: Additional parser arguments

        Returns:
            BatchProcessingResult with processing statistics
        """
        start_time = time.time()

        # Filter to supported files
        supported_files = self.filter_supported_files(file_paths, recursive)

        if not supported_files:
            self.logger.warning("No supported files found to process")
            return BatchProcessingResult(
                successful_files=[],
                failed_files=[],
                total_files=0,
                processing_time=0.0,
                errors={},
                output_dir=output_dir,
                dry_run=dry_run,
            )

        self.logger.info(f"Found {len(supported_files)} files to process")

        # Create output directory before reading/writing the incremental manifest
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        skipped_files: List[str] = []
        manifest: Dict[str, Dict[str, object]] = {}
        signatures: Dict[str, Dict[str, object]] = {}
        files_to_process = supported_files
        if incremental:
            manifest = self._load_incremental_manifest(output_dir)
            files_to_process, skipped_files, signatures = (
                self._filter_incremental_files(supported_files, manifest)
            )
            self.logger.info(
                f"Incremental scan: {len(files_to_process)} changed files, "
                f"{len(skipped_files)} unchanged files"
            )

        if dry_run:
            self.logger.info(
                f"Dry run enabled. {len(files_to_process)} files would be processed."
            )
            return BatchProcessingResult(
                successful_files=files_to_process,
                failed_files=[],
                total_files=len(supported_files),
                processing_time=0.0,
                errors={},
                output_dir=output_dir,
                dry_run=True,
                skipped_files=skipped_files,
            )

        # Process files in parallel
        successful_files = []
        failed_files = []
        errors = {}

        # Create progress bar if requested
        pbar = None
        if self.show_progress:
            pbar = tqdm(
                total=len(files_to_process),
                desc=f"Processing files ({self.parser_type})",
                unit="file",
            )

        future_to_file = {}
        try:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # Submit all tasks
                future_to_file = {
                    executor.submit(
                        self.process_single_file,
                        file_path,
                        output_dir,
                        parse_method,
                        **kwargs,
                    ): file_path
                    for file_path in files_to_process
                }

                # Wait up to timeout_per_file for each submitted file. Passing
                # the timeout to as_completed() would incorrectly apply it to
                # the whole batch instead of each individual parse.
                for future, submitted_file in future_to_file.items():
                    try:
                        success, file_path, error_msg = future.result(
                            timeout=self.timeout_per_file
                        )
                    except TimeoutError:
                        # cancel() only prevents a not-yet-started task from
                        # running; a parse already in progress keeps running in
                        # its worker thread. We still record the file as failed
                        # and move on so one slow file cannot stall the batch.
                        future.cancel()
                        success = False
                        file_path = submitted_file
                        error_msg = f"Processing timed out after {self.timeout_per_file} seconds"

                    if success:
                        successful_files.append(file_path)
                    else:
                        failed_files.append(file_path)
                        errors[file_path] = error_msg

                    if pbar:
                        pbar.update(1)

        except Exception as e:
            self.logger.error(f"Batch processing failed: {str(e)}")
            # Mark remaining files as failed
            for future in future_to_file:
                if not future.done():
                    file_path = future_to_file[future]
                    failed_files.append(file_path)
                    errors[file_path] = f"Processing interrupted: {str(e)}"
                    if pbar:
                        pbar.update(1)

        finally:
            if pbar:
                pbar.close()

        if incremental and successful_files:
            for file_path in successful_files:
                signature = signatures.get(file_path)
                if signature:
                    manifest[signature["path"]] = signature
            self._save_incremental_manifest(output_dir, manifest)

        processing_time = time.time() - start_time

        # Create result
        result = BatchProcessingResult(
            successful_files=successful_files,
            failed_files=failed_files,
            total_files=len(supported_files),
            processing_time=processing_time,
            errors=errors,
            output_dir=output_dir,
            dry_run=False,
            skipped_files=skipped_files,
        )

        # Log summary
        self.logger.info(result.summary())

        return result

    async def process_batch_async(
        self,
        file_paths: List[str],
        output_dir: str,
        parse_method: str = "auto",
        recursive: bool = True,
        dry_run: bool = False,
        incremental: bool = False,
        **kwargs,
    ) -> BatchProcessingResult:
        """
        Async version of batch processing

        Args:
            file_paths: List of file paths or directories to process
            output_dir: Base output directory
            parse_method: Parsing method for all files
            recursive: Whether to search directories recursively
            dry_run: When True, only list files without processing them
            incremental: When True, skip unchanged files based on the batch manifest
            **kwargs: Additional parser arguments

        Returns:
            BatchProcessingResult with processing statistics
        """
        # Run the sync version in a thread pool
        loop = asyncio.get_event_loop()
        process_func = partial(
            self.process_batch,
            file_paths=file_paths,
            output_dir=output_dir,
            parse_method=parse_method,
            recursive=recursive,
            dry_run=dry_run,
            incremental=incremental,
            **kwargs,
        )
        return await loop.run_in_executor(None, process_func)


def batch_main():
    """Command-line interface for batch parsing."""
    parser = argparse.ArgumentParser(description="Batch document parsing")
    parser.add_argument("paths", nargs="+", help="File paths or directories to process")
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument("--parser", default="mineru", help="Parser to use")
    parser.add_argument("--method", choices=["auto", "txt", "ocr"], default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--incremental", action="store_true")

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    try:
        batch_parser = BatchParser(
            parser_type=args.parser,
            max_workers=args.workers,
            show_progress=not args.no_progress,
            timeout_per_file=args.timeout,
        )
        result = batch_parser.process_batch(
            file_paths=args.paths,
            output_dir=args.output,
            parse_method=args.method,
            recursive=args.recursive,
            dry_run=args.dry_run,
            incremental=args.incremental,
        )
        print("\n" + result.summary())
        return 1 if result.failed_files else 0
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1


class BatchMixin:
    """BatchMixin class containing batch processing functionality for DMSUsingRAG"""

    # Type hints for mixin attributes (will be available when mixed into DMSUsingRAG)
    config: "DMSUsingRAGConfig"
    logger: logging.Logger

    # Type hints for methods that will be available from other mixins
    async def _ensure_lightrag_initialized(self) -> None: ...
    async def process_document_complete(self, file_path: str, **kwargs) -> None: ...

    # ==========================================
    # ORIGINAL BATCH PROCESSING METHOD (RESTORED)
    # ==========================================

    async def process_folder_complete(
        self,
        folder_path: str,
        output_dir: str = None,
        parse_method: str = None,
        display_stats: bool = None,
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        file_extensions: Optional[List[str]] = None,
        recursive: bool = None,
        max_workers: int = None,
    ):
        """
        Process all supported files in a folder

        Args:
            folder_path: Path to the folder containing files to process
            output_dir: Directory for parsed outputs (optional)
            parse_method: Parsing method to use (optional)
            display_stats: Whether to display statistics (optional)
            split_by_character: Character to split by (optional)
            split_by_character_only: Whether to split only by character (optional)
            file_extensions: List of file extensions to process (optional)
            recursive: Whether to process folders recursively (optional)
            max_workers: Maximum number of workers for concurrent processing (optional)
        """
        if output_dir is None:
            output_dir = self.config.parser_output_dir
        if parse_method is None:
            parse_method = self.config.parse_method
        if display_stats is None:
            display_stats = True
        if file_extensions is None:
            file_extensions = self.config.supported_file_extensions
        if recursive is None:
            recursive = self.config.recursive_folder_processing
        if max_workers is None:
            max_workers = self.config.max_concurrent_files

        init_result = await self._ensure_lightrag_initialized()
        if not init_result or not init_result.get("success"):
            raise RuntimeError(
                f"LightRAG initialization failed: {(init_result or {}).get('error', 'unknown error')}"
            )

        # Get all files in the folder
        folder_path_obj = Path(folder_path)
        if not folder_path_obj.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        # Collect files once and compare normalized suffixes so discovery is
        # case-insensitive on every platform.
        normalized_extensions = {
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in file_extensions
        }
        candidates = (
            folder_path_obj.rglob("*") if recursive else folder_path_obj.glob("*")
        )
        files_to_process = [
            path
            for path in candidates
            if path.is_file() and path.suffix.lower() in normalized_extensions
        ]

        if not files_to_process:
            self.logger.warning(f"No supported files found in {folder_path}")
            return

        self.logger.info(
            f"Found {len(files_to_process)} files to process in {folder_path}"
        )

        # Create output directory if it doesn't exist
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Process files with controlled concurrency
        semaphore = asyncio.Semaphore(max_workers)
        tasks = []

        async def process_single_file(file_path: Path):
            async with semaphore:
                is_in_subdir = (
                    lambda file_path, dir_path: (
                        len(file_path.relative_to(dir_path).parents) > 1
                    )
                )(file_path, folder_path_obj)

                try:
                    await self.process_document_complete(
                        str(file_path),
                        output_dir=(
                            output_dir
                            if not is_in_subdir
                            else str(
                                output_path
                                / file_path.parent.relative_to(folder_path_obj)
                            )
                        ),
                        parse_method=parse_method,
                        split_by_character=split_by_character,
                        split_by_character_only=split_by_character_only,
                        file_name=(
                            None
                            if not is_in_subdir
                            else str(file_path.relative_to(folder_path_obj))
                        ),
                    )
                    return True, str(file_path), None
                except Exception as e:
                    self.logger.error(f"Failed to process {file_path}: {str(e)}")
                    return False, str(file_path), str(e)

        # Create tasks for all files
        for file_path in files_to_process:
            task = asyncio.create_task(process_single_file(file_path))
            tasks.append(task)

        # Wait for all tasks to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        successful_files = []
        failed_files = []
        for result in results:
            if isinstance(result, Exception):
                failed_files.append(("unknown", str(result)))
            else:
                success, file_path, error = result
                if success:
                    successful_files.append(file_path)
                else:
                    failed_files.append((file_path, error))

        # Display statistics if requested
        if display_stats:
            self.logger.info("Processing complete!")
            self.logger.info(f"  Successful: {len(successful_files)} files")
            self.logger.info(f"  Failed: {len(failed_files)} files")
            if failed_files:
                self.logger.warning("Failed files:")
                for file_path, error in failed_files:
                    self.logger.warning(f"  - {file_path}: {error}")

    # ==========================================
    # NEW ENHANCED BATCH PROCESSING METHODS
    # ==========================================

    def process_documents_batch(
        self,
        file_paths: List[str],
        output_dir: Optional[str] = None,
        parse_method: Optional[str] = None,
        max_workers: Optional[int] = None,
        recursive: Optional[bool] = None,
        show_progress: bool = True,
        incremental: bool = False,
        **kwargs,
    ) -> BatchProcessingResult:
        """
        Process multiple documents in batch using the new BatchParser

        Args:
            file_paths: List of file paths or directories to process
            output_dir: Output directory for parsed files
            parse_method: Parsing method to use
            max_workers: Maximum number of workers for parallel processing
            recursive: Whether to process directories recursively
            show_progress: Whether to show progress bar
            incremental: Whether to skip files unchanged since the last successful batch run
            **kwargs: Additional arguments passed to the parser

        Returns:
            BatchProcessingResult: Results of the batch processing
        """
        # Use config defaults if not specified
        if output_dir is None:
            output_dir = self.config.parser_output_dir
        if parse_method is None:
            parse_method = self.config.parse_method
        if max_workers is None:
            max_workers = self.config.max_concurrent_files
        if recursive is None:
            recursive = self.config.recursive_folder_processing

        # Create batch parser
        batch_parser = BatchParser(
            parser_type=self.config.parser,
            max_workers=max_workers,
            show_progress=show_progress,
            skip_installation_check=True,  # Skip installation check for better UX
        )

        # Process batch
        return batch_parser.process_batch(
            file_paths=file_paths,
            output_dir=output_dir,
            parse_method=parse_method,
            recursive=recursive,
            incremental=incremental,
            **kwargs,
        )

    async def process_documents_batch_async(
        self,
        file_paths: List[str],
        output_dir: Optional[str] = None,
        parse_method: Optional[str] = None,
        max_workers: Optional[int] = None,
        recursive: Optional[bool] = None,
        show_progress: bool = True,
        incremental: bool = False,
        **kwargs,
    ) -> BatchProcessingResult:
        """
        Asynchronously process multiple documents in batch

        Args:
            file_paths: List of file paths or directories to process
            output_dir: Output directory for parsed files
            parse_method: Parsing method to use
            max_workers: Maximum number of workers for parallel processing
            recursive: Whether to process directories recursively
            show_progress: Whether to show progress bar
            incremental: Whether to skip files unchanged since the last successful batch run
            **kwargs: Additional arguments passed to the parser

        Returns:
            BatchProcessingResult: Results of the batch processing
        """
        # Use config defaults if not specified
        if output_dir is None:
            output_dir = self.config.parser_output_dir
        if parse_method is None:
            parse_method = self.config.parse_method
        if max_workers is None:
            max_workers = self.config.max_concurrent_files
        if recursive is None:
            recursive = self.config.recursive_folder_processing

        # Create batch parser
        batch_parser = BatchParser(
            parser_type=self.config.parser,
            max_workers=max_workers,
            show_progress=show_progress,
            skip_installation_check=True,  # Skip installation check for better UX
        )

        # Process batch asynchronously
        return await batch_parser.process_batch_async(
            file_paths=file_paths,
            output_dir=output_dir,
            parse_method=parse_method,
            recursive=recursive,
            incremental=incremental,
            **kwargs,
        )

    def get_supported_file_extensions(self) -> List[str]:
        """Get list of supported file extensions for batch processing"""
        try:
            batch_parser = BatchParser(parser_type=self.config.parser)
            return batch_parser.get_supported_extensions()
        except Exception:
            self.logger.exception("Failed to get list of supported file extensions")
            return []

    def filter_supported_files(
        self, file_paths: List[str], recursive: Optional[bool] = None
    ) -> List[str]:
        """
        Filter file paths to only include supported file types

        Args:
            file_paths: List of file paths to filter
            recursive: Whether to process directories recursively

        Returns:
            List of supported file paths
        """
        if recursive is None:
            recursive = self.config.recursive_folder_processing

        batch_parser = BatchParser(parser_type=self.config.parser)
        return batch_parser.filter_supported_files(file_paths, recursive)

    async def process_documents_with_rag_batch(
        self,
        file_paths: List[str],
        output_dir: Optional[str] = None,
        parse_method: Optional[str] = None,
        max_workers: Optional[int] = None,
        recursive: Optional[bool] = None,
        show_progress: bool = True,
        incremental: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Process documents in batch and then add them to RAG

        This method combines document parsing and RAG insertion:
        1. First, parse all documents using batch processing
        2. Then, process each successfully parsed document with RAG

        Args:
            file_paths: List of file paths or directories to process
            output_dir: Output directory for parsed files
            parse_method: Parsing method to use
            max_workers: Maximum number of workers for parallel processing
            recursive: Whether to process directories recursively
            show_progress: Whether to show progress bar
            incremental: Whether to skip files unchanged since the last successful batch run
            **kwargs: Additional arguments passed to the parser

        Returns:
            Dict containing both parse results and RAG processing results
        """
        start_time = time.time()
        callback_manager = getattr(self, "callback_manager", None)
        total_files = len(file_paths)

        if callback_manager is not None:
            callback_manager.dispatch(
                "on_batch_start",
                file_count=total_files,
            )

        # Use config defaults if not specified
        if output_dir is None:
            output_dir = self.config.parser_output_dir
        if parse_method is None:
            parse_method = self.config.parse_method
        if max_workers is None:
            max_workers = self.config.max_concurrent_files
        if recursive is None:
            recursive = self.config.recursive_folder_processing

        self.logger.info("Starting batch processing with RAG integration")

        # Step 1: Parse documents in batch
        parse_result = self.process_documents_batch(
            file_paths=file_paths,
            output_dir=output_dir,
            parse_method=parse_method,
            max_workers=max_workers,
            recursive=recursive,
            show_progress=show_progress,
            incremental=incremental,
            **kwargs,
        )

        # Step 2: Process with RAG
        # Initialize RAG system
        init_result = await self._ensure_lightrag_initialized()
        if not init_result or not init_result.get("success"):
            raise RuntimeError(
                f"LightRAG initialization failed: {(init_result or {}).get('error', 'unknown error')}"
            )

        # Then, process each successful file with RAG
        rag_results = {}

        if parse_result.successful_files:
            self.logger.info(
                f"Processing {len(parse_result.successful_files)} files with RAG"
            )

            # Process files with RAG (this could be parallelized in the future)
            for file_path in parse_result.successful_files:
                try:
                    # Process the successfully parsed file with RAG
                    await self.process_document_complete(
                        file_path,
                        output_dir=output_dir,
                        parse_method=parse_method,
                        **kwargs,
                    )

                    # Get some statistics about the processed content
                    # This would require additional tracking in the RAG system
                    rag_results[file_path] = {"status": "success", "processed": True}

                except Exception as e:
                    self.logger.error(
                        f"Failed to process {file_path} with RAG: {str(e)}"
                    )
                    rag_results[file_path] = {
                        "status": "failed",
                        "error": str(e),
                        "processed": False,
                    }

        processing_time = time.time() - start_time

        successful_rag_files = len([r for r in rag_results.values() if r["processed"]])
        failed_rag_files = len([r for r in rag_results.values() if not r["processed"]])

        if callback_manager is not None:
            callback_manager.dispatch(
                "on_batch_complete",
                total_files=total_files,
                successful=successful_rag_files,
                failed=failed_rag_files,
                duration_seconds=processing_time,
            )

        return {
            "parse_result": parse_result,
            "rag_results": rag_results,
            "total_processing_time": processing_time,
            "successful_rag_files": successful_rag_files,
            "failed_rag_files": failed_rag_files,
        }

