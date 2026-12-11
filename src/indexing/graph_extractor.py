"""Entity, relationship, and multimodal feature extraction (images, tables, equations, audio, video)."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import asdict, dataclass
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

from lightrag.kg.shared_storage import get_namespace_data, get_pipeline_status_lock
from lightrag.lightrag import LightRAG
from lightrag.operate import extract_entities, merge_nodes_and_edges
from lightrag.utils import compute_mdhash_id, logger

from src.generation.prompts import PROMPTS
from src.ingestion.chunker import (
    format_table_body,
    get_equation_text_and_format,
    get_table_body,
    normalize_caption_list,
)

# === Context & Core Modal Extractors ===
@dataclass
class ContextConfig:
    """Configuration for context extraction"""

    context_window: int = 1  # Window size for context extraction
    context_mode: str = "page"  # "page", "chunk", "token"
    max_context_tokens: int = 2000  # Maximum context tokens
    include_headers: bool = True  # Whether to include headers/titles
    include_captions: bool = True  # Whether to include image/table captions
    filter_content_types: List[str] = None  # Content types to include

    def __post_init__(self):
        if self.filter_content_types is None:
            self.filter_content_types = ["text"]


class ContextExtractor:
    """Universal context extractor supporting multiple content source formats"""

    def __init__(self, config: ContextConfig = None, tokenizer=None):
        """Initialize context extractor

        Args:
            config: Context extraction configuration
            tokenizer: Tokenizer for accurate token counting
        """
        self.config = config or ContextConfig()
        self.tokenizer = tokenizer

    def extract_context(
        self,
        content_source: Any,
        current_item_info: Dict[str, Any],
        content_format: str = "auto",
    ) -> str:
        """Extract context for current item from content source

        Args:
            content_source: Source content (list, dict, or other format)
            current_item_info: Information about current item (page_idx, index, etc.)
            content_format: Format hint for content source ("minerU", "text_chunks", "auto", etc.)

        Returns:
            Extracted context text
        """
        if not content_source and not self.config.context_window:
            return ""

        try:
            # Use format hint if provided, otherwise auto-detect
            if content_format == "minerU" and isinstance(content_source, list):
                return self._extract_from_content_list(
                    content_source, current_item_info
                )
            elif content_format == "text_chunks" and isinstance(content_source, list):
                return self._extract_from_text_chunks(content_source, current_item_info)
            elif content_format == "text" and isinstance(content_source, str):
                return self._extract_from_text_source(content_source, current_item_info)
            else:
                # Auto-detect content source format
                if isinstance(content_source, list):
                    return self._extract_from_content_list(
                        content_source, current_item_info
                    )
                elif isinstance(content_source, dict):
                    return self._extract_from_dict_source(
                        content_source, current_item_info
                    )
                elif isinstance(content_source, str):
                    return self._extract_from_text_source(
                        content_source, current_item_info
                    )
                else:
                    logger.warning(
                        f"Unsupported content source type: {type(content_source)}"
                    )
                    return ""
        except Exception as e:
            logger.error(f"Error extracting context: {e}")
            return ""

    def _extract_from_content_list(
        self, content_list: List[Dict], current_item_info: Dict
    ) -> str:
        """Extract context from MinerU-style content list

        Args:
            content_list: List of content items with page_idx and type info
            current_item_info: Current item information

        Returns:
            Context text from surrounding pages/chunks
        """
        if self.config.context_mode == "page":
            return self._extract_page_context(content_list, current_item_info)
        elif self.config.context_mode == "chunk":
            return self._extract_chunk_context(content_list, current_item_info)
        else:
            return self._extract_page_context(content_list, current_item_info)

    def _extract_page_context(
        self, content_list: List[Dict], current_item_info: Dict
    ) -> str:
        """Extract context based on page boundaries

        Args:
            content_list: List of content items
            current_item_info: Current item with page_idx

        Returns:
            Context text from surrounding pages
        """
        current_page = current_item_info.get("page_idx", 0)
        window_size = self.config.context_window

        start_page = max(0, current_page - window_size)
        end_page = current_page + window_size + 1

        context_texts = []

        for item in content_list:
            item_page = item.get("page_idx", 0)
            item_type = item.get("type", "")

            # Check if item is within context window and matches filter criteria
            if (
                start_page <= item_page < end_page
                and item_type in self.config.filter_content_types
            ):
                text_content = self._extract_text_from_item(item)
                if text_content and text_content.strip():
                    # Add page marker for better context understanding
                    if item_page != current_page:
                        context_texts.append(f"[Page {item_page}] {text_content}")
                    else:
                        context_texts.append(text_content)

        context = "\n".join(context_texts)
        return self._truncate_context(context)

    def _extract_chunk_context(
        self, content_list: List[Dict], current_item_info: Dict
    ) -> str:
        """Extract context based on content chunks

        Args:
            content_list: List of content items
            current_item_info: Current item with index info

        Returns:
            Context text from surrounding chunks
        """
        current_index = current_item_info.get("index", 0)
        window_size = self.config.context_window

        start_idx = max(0, current_index - window_size)
        end_idx = min(len(content_list), current_index + window_size + 1)

        context_texts = []

        for i in range(start_idx, end_idx):
            if i != current_index:
                item = content_list[i]
                item_type = item.get("type", "")

                if item_type in self.config.filter_content_types:
                    text_content = self._extract_text_from_item(item)
                    if text_content and text_content.strip():
                        context_texts.append(text_content)

        context = "\n".join(context_texts)
        return self._truncate_context(context)

    def _extract_text_from_item(self, item: Dict) -> str:
        """Extract text content from a content item

        Args:
            item: Content item dictionary

        Returns:
            Extracted text content
        """
        item_type = item.get("type", "")

        if item_type == "text":
            text = item.get("text", "")
            text_level = item.get("text_level", 0)

            # Add header indication for structured content·
            if self.config.include_headers and text_level > 0:
                return f"{'#' * text_level} {text}"
            return text

        elif item_type == "image" and self.config.include_captions:
            captions = item.get("image_caption", item.get("img_caption", []))
            if captions:
                return f"[Image: {', '.join(captions)}]"

        elif item_type == "table" and self.config.include_captions:
            captions = item.get("table_caption", [])
            if captions:
                return f"[Table: {', '.join(captions)}]"

        return ""

    def _extract_from_dict_source(
        self, dict_source: Dict, current_item_info: Dict
    ) -> str:
        """Extract context from dictionary-based content source

        Args:
            dict_source: Dictionary containing content
            current_item_info: Current item information

        Returns:
            Extracted context text
        """
        # Handle different dictionary structures
        if "content" in dict_source:
            context = str(dict_source["content"])
        elif "text" in dict_source:
            context = str(dict_source["text"])
        else:
            # Try to extract any string values
            text_parts = []
            for value in dict_source.values():
                if isinstance(value, str):
                    text_parts.append(value)
            context = "\n".join(text_parts)

        return self._truncate_context(context)

    def _extract_from_text_source(
        self, text_source: str, current_item_info: Dict
    ) -> str:
        """Extract context from plain text source

        Args:
            text_source: Plain text content
            current_item_info: Current item information

        Returns:
            Truncated text context
        """
        return self._truncate_context(text_source)

    def _extract_from_text_chunks(
        self, text_chunks: List[str], current_item_info: Dict
    ) -> str:
        """Extract context from simple text chunks list

        Args:
            text_chunks: List of text strings
            current_item_info: Current item information with index

        Returns:
            Context text from surrounding chunks
        """
        current_index = current_item_info.get("index", 0)
        window_size = self.config.context_window

        start_idx = max(0, current_index - window_size)
        end_idx = min(len(text_chunks), current_index + window_size + 1)

        context_texts = []
        for i in range(start_idx, end_idx):
            if i != current_index:  # Exclude current chunk
                if i < len(text_chunks):
                    chunk_text = str(text_chunks[i]).strip()
                    if chunk_text:
                        context_texts.append(chunk_text)

        context = "\n".join(context_texts)
        return self._truncate_context(context)

    def _truncate_context(self, context: str) -> str:
        """Truncate context to maximum token limit

        Args:
            context: Context text to truncate

        Returns:
            Truncated context text
        """
        if not context:
            return ""

        # Use tokenizer if available for accurate token counting
        if self.tokenizer:
            tokens = self.tokenizer.encode(context)
            if len(tokens) <= self.config.max_context_tokens:
                return context

            # Truncate to max tokens and decode back to text
            truncated_tokens = tokens[: self.config.max_context_tokens]
            truncated_text = self.tokenizer.decode(truncated_tokens)

            # Try to end at a sentence boundary
            last_period = truncated_text.rfind(".")
            last_newline = truncated_text.rfind("\n")

            if last_period > len(truncated_text) * 0.8:
                return truncated_text[: last_period + 1]
            elif last_newline > len(truncated_text) * 0.8:
                return truncated_text[:last_newline]
            else:
                return truncated_text + "..."
        else:
            # Fallback to character-based truncation if no tokenizer
            if len(context) <= self.config.max_context_tokens:
                return context

            # Simple truncation - fallback when no tokenizer available
            truncated = context[: self.config.max_context_tokens]

            # Try to end at a sentence boundary
            last_period = truncated.rfind(".")
            last_newline = truncated.rfind("\n")

            if last_period > len(truncated) * 0.8:
                return truncated[: last_period + 1]
            elif last_newline > len(truncated) * 0.8:
                return truncated[:last_newline]
            else:
                return truncated + "..."


class BaseModalProcessor:
    """Base class for modal processors"""

    def __init__(
        self,
        lightrag: LightRAG,
        modal_caption_func,
        context_extractor: ContextExtractor = None,
    ):
        """Initialize base processor

        Args:
            lightrag: LightRAG instance
            modal_caption_func: Function for generating descriptions
            context_extractor: Context extractor instance
        """
        self.lightrag = lightrag
        self.modal_caption_func = modal_caption_func

        # Use LightRAG's storage instances
        self.text_chunks_db = lightrag.text_chunks
        self.chunks_vdb = lightrag.chunks_vdb
        self.entities_vdb = lightrag.entities_vdb
        self.relationships_vdb = lightrag.relationships_vdb
        self.knowledge_graph_inst = lightrag.chunk_entity_relation_graph

        # Use LightRAG's configuration and functions
        self.embedding_func = lightrag.embedding_func
        self.llm_model_func = lightrag.llm_model_func
        build_global_config = getattr(lightrag, "_build_global_config", None)
        if callable(build_global_config):
            self.global_config = build_global_config()
        else:
            self.global_config = asdict(lightrag)
        self.hashing_kv = lightrag.llm_response_cache
        self.tokenizer = lightrag.tokenizer

        # Initialize context extractor with tokenizer if not provided
        if context_extractor is None:
            self.context_extractor = ContextExtractor(tokenizer=self.tokenizer)
        else:
            self.context_extractor = context_extractor
            # Update tokenizer if context_extractor doesn't have one
            if self.context_extractor.tokenizer is None:
                self.context_extractor.tokenizer = self.tokenizer

        # Content source for context extraction
        self.content_source = None
        self.content_format = "auto"

    def set_content_source(self, content_source: Any, content_format: str = "auto"):
        """Set content source for context extraction

        Args:
            content_source: Source content for context extraction
            content_format: Format of content source ("minerU", "text_chunks", "auto")
        """
        self.content_source = content_source
        self.content_format = content_format
        logger.info(f"Content source set with format: {content_format}")

    def _get_context_for_item(self, item_info: Dict[str, Any]) -> str:
        """Get context for current processing item

        Args:
            item_info: Information about current item (page_idx, index, etc.)

        Returns:
            Context text for the item
        """
        if not self.content_source:
            return ""

        try:
            context = self.context_extractor.extract_context(
                self.content_source, item_info, self.content_format
            )
            if context:
                logger.debug(
                    f"Extracted context of length {len(context)} for item: {item_info}"
                )
            return context
        except Exception as e:
            logger.error(f"Error getting context for item {item_info}: {e}")
            return ""

    async def generate_description_only(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate text description and entity info only, without entity relation extraction.
        Used for batch processing stage 1.

        Args:
            modal_content: Modal content to process
            content_type: Type of modal content
            item_info: Item information for context extraction
            entity_name: Optional predefined entity name

        Returns:
            Tuple of (description, entity_info)
        """
        # Subclasses must implement this method
        raise NotImplementedError("Subclasses must implement this method")

    async def generate_chunk_sections(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> List[Dict[str, Any]]:
        """Generate one or more chunk sections for a single modal item.

        This is the 1->N counterpart of :meth:`generate_description_only`. Most
        processors map one item to exactly one chunk, so the default simply wraps
        ``generate_description_only`` in a single-element list. Processors that may
        emit several ordered chunks for one item (e.g. long audio/video split into
        time windows) override this to return multiple sections.

        Each section is a dict with keys:
            - ``description``: the section text
            - ``entity_info``: the entity dict for this section
            - ``window_meta``: optional ``{"start", "end", "part", "total"}`` used
              by the chunk template / entity naming; ``None`` for single-section items.

        Returns:
            List of section dicts (at least one element).
        """
        description, entity_info = await self.generate_description_only(
            modal_content, content_type, item_info, entity_name
        )
        return [
            {
                "description": description,
                "entity_info": entity_info,
                "window_meta": None,
            }
        ]

    def _count_tokens(self, text: str) -> int:
        """Best-effort token count, falling back to a char-based estimate."""
        if self.tokenizer is not None:
            try:
                return len(self.tokenizer.encode(text))
            except Exception:
                pass
        # Rough fallback (~4 chars/token) when no tokenizer is available
        return max(1, len(text) // 4)

    def _chunk_token_budget(self, default: int = 1200) -> int:
        """Token budget per modal chunk, derived from LightRAG's chunk size."""
        try:
            value = self.global_config.get("chunk_token_size", default)
        except AttributeError:
            value = default
        try:
            value = int(value)
        except (TypeError, ValueError):
            value = default
        return value if value > 0 else default

    async def _create_entity_and_chunk(
        self,
        modal_chunk: str,
        entity_info: Dict[str, Any],
        file_path: str,
        batch_mode: bool = False,
        doc_id: str = None,
        chunk_order_index: int = 0,
    ) -> Tuple[str, Dict[str, Any]]:
        """Create entity and text chunk"""
        # Create chunk
        chunk_id = compute_mdhash_id(str(modal_chunk), prefix="chunk-")
        tokens = len(self.tokenizer.encode(modal_chunk))

        # Use provided doc_id or generate one from chunk_id for backward compatibility
        actual_doc_id = doc_id if doc_id else chunk_id

        chunk_data = {
            "tokens": tokens,
            "content": modal_chunk,
            "chunk_order_index": chunk_order_index,
            "full_doc_id": actual_doc_id,  # Use proper document ID
            "file_path": file_path,
        }

        # Store chunk
        await self.text_chunks_db.upsert({chunk_id: chunk_data})

        # Store chunk in vector database for retrieval
        chunk_vdb_data = {
            chunk_id: {
                "content": modal_chunk,
                "full_doc_id": actual_doc_id,
                "tokens": tokens,
                "chunk_order_index": chunk_order_index,
                "file_path": file_path,
            }
        }
        await self.chunks_vdb.upsert(chunk_vdb_data)

        # Create entity node
        node_data = {
            "entity_id": entity_info["entity_name"],
            "entity_type": entity_info["entity_type"],
            "description": entity_info["summary"],
            "source_id": chunk_id,
            "file_path": file_path,
            "created_at": int(time.time()),
        }

        await self.knowledge_graph_inst.upsert_node(
            entity_info["entity_name"], node_data
        )

        # Insert entity into vector database
        entity_vdb_data = {
            compute_mdhash_id(entity_info["entity_name"], prefix="ent-"): {
                "entity_name": entity_info["entity_name"],
                "entity_type": entity_info["entity_type"],
                "content": f"{entity_info['entity_name']}\n{entity_info['summary']}",
                "source_id": chunk_id,
                "file_path": file_path,
            }
        }
        await self.entities_vdb.upsert(entity_vdb_data)

        # Process entity and relationship extraction
        chunk_results = await self._process_chunk_for_extraction(
            chunk_id, entity_info["entity_name"], batch_mode
        )

        return (
            entity_info["summary"],
            {
                "entity_name": entity_info["entity_name"],
                "entity_type": entity_info["entity_type"],
                "description": entity_info["summary"],
                "chunk_id": chunk_id,
            },
            chunk_results,
        )

    @staticmethod
    def _strip_thinking_tags(text: str) -> str:
        """Remove <think>/<thinking> tags produced by reasoning models.

        Models such as DeepSeek-R1 and Qwen2.5-think wrap their internal
        chain-of-thought in ``<think>…</think>`` or ``<thinking>…</thinking>``
        blocks before emitting the final answer.  When JSON parsing fails and
        the raw LLM response is used as a fallback, storing the entire response
        (including the reasoning preamble) pollutes the knowledge graph with
        internal model thoughts rather than actual content descriptions.

        This helper strips those blocks so that only the final answer text is
        stored or surfaced to callers.
        """
        import re

        cleaned = re.sub(
            r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE
        )
        cleaned = re.sub(
            r"<thinking>.*?</thinking>", "", cleaned, flags=re.DOTALL | re.IGNORECASE
        )
        return cleaned.strip()

    def _robust_json_parse(self, response: str) -> dict:
        """Robust JSON parsing with multiple fallback strategies"""

        # Strategy 1: Try direct parsing first
        for json_candidate in self._extract_all_json_candidates(response):
            result = self._try_parse_json(json_candidate)
            if result:
                return result

        # Strategy 2: Try with basic cleanup
        for json_candidate in self._extract_all_json_candidates(response):
            cleaned = self._basic_json_cleanup(json_candidate)
            result = self._try_parse_json(cleaned)
            if result:
                return result

        # Strategy 3: Try progressive quote fixing
        for json_candidate in self._extract_all_json_candidates(response):
            fixed = self._progressive_quote_fix(json_candidate)
            result = self._try_parse_json(fixed)
            if result:
                return result

        # Strategy 4: Fallback to regex field extraction
        return self._extract_fields_with_regex(response)

    def _extract_all_json_candidates(self, response: str) -> list:
        """Extract all possible JSON candidates from response"""
        candidates = []

        import re

        # Pre-process: Remove thinking/reasoning tags that some models use
        # This handles models like qwen2.5-think, deepseek-r1 that wrap reasoning in tags
        cleaned_response = re.sub(
            r"<think>.*?</think>", "", response, flags=re.DOTALL | re.IGNORECASE
        )
        cleaned_response = re.sub(
            r"<thinking>.*?</thinking>",
            "",
            cleaned_response,
            flags=re.DOTALL | re.IGNORECASE,
        )

        # Method 1: JSON in code blocks
        json_blocks = re.findall(
            r"```(?:json)?\s*(\{.*?\})\s*```", cleaned_response, re.DOTALL
        )
        candidates.extend(json_blocks)

        # Method 2: Balanced braces
        brace_count = 0
        start_pos = -1

        for i, char in enumerate(cleaned_response):
            if char == "{":
                if brace_count == 0:
                    start_pos = i
                brace_count += 1
            elif char == "}":
                brace_count -= 1
                if brace_count == 0 and start_pos != -1:
                    candidates.append(cleaned_response[start_pos : i + 1])

        # Method 3: Simple regex fallback
        simple_match = re.search(r"\{.*\}", cleaned_response, re.DOTALL)
        if simple_match:
            candidates.append(simple_match.group(0))

        return candidates

    def _try_parse_json(self, json_str: str) -> dict:
        """Try to parse JSON string, return None if failed"""
        if not json_str or not json_str.strip():
            return None

        try:
            return json.loads(json_str)
        except (json.JSONDecodeError, ValueError):
            return None

    def _basic_json_cleanup(self, json_str: str) -> str:
        """Basic cleanup for common JSON issues"""
        # Remove extra whitespace
        json_str = json_str.strip()

        # Fix common quote issues
        json_str = json_str.replace('"', '"').replace('"', '"')  # Smart quotes
        json_str = json_str.replace(""", "'").replace(""", "'")  # Smart apostrophes

        # Fix trailing commas (simple case)
        json_str = re.sub(r",(\s*[}\]])", r"\1", json_str)

        return json_str

    def _progressive_quote_fix(self, json_str: str) -> str:
        """Progressive fixing of quote and escape issues"""
        # Only escape unescaped backslashes before quotes
        json_str = re.sub(r'(?<!\\)\\(?=")', r"\\\\", json_str)

        # Fix unescaped backslashes in string values (more conservative)
        def fix_string_content(match):
            content = match.group(1)
            # Only escape obvious problematic patterns
            content = re.sub(r"\\(?=[a-zA-Z])", r"\\\\", content)  # \alpha -> \\alpha
            return f'"{content}"'

        json_str = re.sub(r'"([^"]*(?:\\.[^"]*)*)"', fix_string_content, json_str)
        return json_str

    def _extract_fields_with_regex(self, response: str) -> dict:
        """Extract required fields using regex as last resort"""
        logger.warning("Using regex fallback for JSON parsing")

        # Extract detailed_description
        desc_match = re.search(
            r'"detailed_description":\s*"([^"]*(?:\\.[^"]*)*)"', response, re.DOTALL
        )
        description = desc_match.group(1) if desc_match else ""

        # Extract entity_name
        name_match = re.search(r'"entity_name":\s*"([^"]*(?:\\.[^"]*)*)"', response)
        entity_name = name_match.group(1) if name_match else "unknown_entity"

        # Extract entity_type
        type_match = re.search(r'"entity_type":\s*"([^"]*(?:\\.[^"]*)*)"', response)
        entity_type = type_match.group(1) if type_match else "unknown"

        # Extract summary
        summary_match = re.search(
            r'"summary":\s*"([^"]*(?:\\.[^"]*)*)"', response, re.DOTALL
        )
        summary = summary_match.group(1) if summary_match else description[:100]

        return {
            "detailed_description": description,
            "entity_info": {
                "entity_name": entity_name,
                "entity_type": entity_type,
                "summary": summary,
            },
        }

    def _extract_json_from_response(self, response: str) -> str:
        """Legacy method - now handled by _extract_all_json_candidates"""
        candidates = self._extract_all_json_candidates(response)
        return candidates[0] if candidates else None

    def _fix_json_escapes(self, json_str: str) -> str:
        """Legacy method - now handled by progressive strategies"""
        return self._progressive_quote_fix(json_str)

    async def _process_chunk_for_extraction(
        self, chunk_id: str, modal_entity_name: str, batch_mode: bool = False
    ):
        """Process chunk for entity and relationship extraction"""
        chunk_data = await self.text_chunks_db.get_by_id(chunk_id)
        if not chunk_data:
            logger.error(f"Chunk {chunk_id} not found")
            return

        # Create text chunk for vector database
        chunk_vdb_data = {
            chunk_id: {
                "content": chunk_data["content"],
                "full_doc_id": chunk_id,
                "tokens": chunk_data["tokens"],
                "chunk_order_index": chunk_data["chunk_order_index"],
                "file_path": chunk_data["file_path"],
            }
        }

        await self.chunks_vdb.upsert(chunk_vdb_data)

        pipeline_status = await get_namespace_data("pipeline_status")
        pipeline_status_lock = get_pipeline_status_lock()

        # Prepare chunk for extraction
        chunks = {chunk_id: chunk_data}

        # Extract entities and relationships
        chunk_results = await extract_entities(
            chunks=chunks,
            global_config=self.global_config,
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
            llm_response_cache=self.hashing_kv,
        )

        # Add "belongs_to" relationships for all extracted entities
        processed_chunk_results = []
        for maybe_nodes, maybe_edges in chunk_results:
            for entity_name in maybe_nodes.keys():
                if entity_name != modal_entity_name:  # Skip self-relationship
                    # Create belongs_to relationship
                    relation_data = {
                        "description": f"Entity {entity_name} belongs to {modal_entity_name}",
                        "keywords": "belongs_to,part_of,contained_in",
                        "source_id": chunk_id,
                        "weight": 10.0,
                        "file_path": chunk_data.get("file_path", "manual_creation"),
                    }
                    await self.knowledge_graph_inst.upsert_edge(
                        entity_name, modal_entity_name, relation_data
                    )

                    relation_id = compute_mdhash_id(
                        entity_name + modal_entity_name, prefix="rel-"
                    )
                    relation_vdb_data = {
                        relation_id: {
                            "src_id": entity_name,
                            "tgt_id": modal_entity_name,
                            "keywords": relation_data["keywords"],
                            "content": f"{relation_data['keywords']}\t{entity_name}\n{modal_entity_name}\n{relation_data['description']}",
                            "source_id": chunk_id,
                            "file_path": chunk_data.get("file_path", "manual_creation"),
                        }
                    }
                    await self.relationships_vdb.upsert(relation_vdb_data)

                    # Add to maybe_edges
                    maybe_edges[(entity_name, modal_entity_name)] = [relation_data]

            processed_chunk_results.append((maybe_nodes, maybe_edges))

        if not batch_mode:
            # Merge with correct file_path parameter
            file_path = chunk_data.get("file_path", "manual_creation")
            doc_id = chunk_data.get("full_doc_id")
            await merge_nodes_and_edges(
                chunk_results=chunk_results,
                knowledge_graph_inst=self.knowledge_graph_inst,
                entity_vdb=self.entities_vdb,
                relationships_vdb=self.relationships_vdb,
                global_config=self.global_config,
                full_entities_storage=self.lightrag.full_entities,
                full_relations_storage=self.lightrag.full_relations,
                doc_id=doc_id,
                pipeline_status=pipeline_status,
                pipeline_status_lock=pipeline_status_lock,
                llm_response_cache=self.hashing_kv,
                entity_chunks_storage=self.lightrag.entity_chunks,
                relation_chunks_storage=self.lightrag.relation_chunks,
                current_file_number=1,
                total_files=1,
                file_path=file_path,
            )

            # Ensure all storage updates are complete
            await self.lightrag._insert_done()

        return processed_chunk_results


class ImageModalProcessor(BaseModalProcessor):
    """Processor specialized for image content"""

    def __init__(
        self,
        lightrag: LightRAG,
        modal_caption_func,
        context_extractor: ContextExtractor = None,
    ):
        """Initialize image processor

        Args:
            lightrag: LightRAG instance
            modal_caption_func: Function for generating descriptions (supporting image understanding)
            context_extractor: Context extractor instance
        """
        super().__init__(lightrag, modal_caption_func, context_extractor)

    def _encode_image_to_base64(self, image_path: str) -> str:
        """Encode image to base64"""
        try:
            with open(image_path, "rb") as image_file:
                encoded_string = base64.b64encode(image_file.read()).decode("utf-8")
            return encoded_string
        except Exception as e:
            logger.error(f"Failed to encode image {image_path}: {e}")
            return ""

    async def generate_description_only(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate image description and entity info only, without entity relation extraction.
        Used for batch processing stage 1.

        Args:
            modal_content: Image content to process
            content_type: Type of modal content ("image")
            item_info: Item information for context extraction
            entity_name: Optional predefined entity name

        Returns:
            Tuple of (enhanced_caption, entity_info)
        """
        try:
            # Parse image content (reuse existing logic)
            if isinstance(modal_content, str):
                try:
                    content_data = json.loads(modal_content)
                except json.JSONDecodeError:
                    content_data = {"description": modal_content}
            else:
                content_data = modal_content

            image_path = content_data.get("img_path")
            captions = content_data.get(
                "image_caption", content_data.get("img_caption", [])
            )
            footnotes = content_data.get(
                "image_footnote", content_data.get("img_footnote", [])
            )
            section_path = content_data.get("_section_path", "")

            # Validate image path
            if not image_path:
                raise ValueError(
                    f"No image path provided in modal_content: {modal_content}"
                )

            # Convert to Path object and check if it exists
            image_path_obj = Path(image_path)
            if not image_path_obj.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")

            # Extract context for current item
            context = ""
            if item_info:
                context = self._get_context_for_item(item_info)

            # Build detailed visual analysis prompt with context
            if context:
                vision_prompt = PROMPTS.get(
                    "vision_prompt_with_context", PROMPTS["vision_prompt"]
                ).format(
                    context=context,
                    section_path=section_path if section_path else "None",
                    entity_name=entity_name
                    if entity_name
                    else "unique descriptive name for this image",
                    image_path=image_path,
                    captions=captions if captions else "None",
                    footnotes=footnotes if footnotes else "None",
                )
            else:
                vision_prompt = PROMPTS["vision_prompt"].format(
                    section_path=section_path if section_path else "None",
                    entity_name=entity_name
                    if entity_name
                    else "unique descriptive name for this image",
                    image_path=image_path,
                    captions=captions if captions else "None",
                    footnotes=footnotes if footnotes else "None",
                )

            # Encode image to base64
            image_base64 = self._encode_image_to_base64(image_path)
            if not image_base64:
                raise RuntimeError(f"Failed to encode image to base64: {image_path}")

            # Call vision model with encoded image
            response = await self.modal_caption_func(
                vision_prompt,
                image_data=image_base64,
                system_prompt=PROMPTS["IMAGE_ANALYSIS_SYSTEM"],
            )

            # Parse response (reuse existing logic)
            enhanced_caption, entity_info = self._parse_response(response, entity_name)

            return enhanced_caption, entity_info

        except Exception as e:
            logger.error(f"Error generating image description: {e}")
            # Fallback processing
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"image_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "image",
                "summary": f"Image content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    async def process_multimodal_content(
        self,
        modal_content,
        content_type: str,
        file_path: str = "manual_creation",
        entity_name: str = None,
        item_info: Dict[str, Any] = None,
        batch_mode: bool = False,
        doc_id: str = None,
        chunk_order_index: int = 0,
    ) -> Tuple[str, Dict[str, Any]]:
        """Process image content with context support"""
        try:
            # Generate description and entity info
            enhanced_caption, entity_info = await self.generate_description_only(
                modal_content, content_type, item_info, entity_name
            )

            # Build complete image content
            if isinstance(modal_content, str):
                try:
                    content_data = json.loads(modal_content)
                except json.JSONDecodeError:
                    content_data = {"description": modal_content}
            else:
                content_data = modal_content

            image_path = content_data.get("img_path", "")
            captions = content_data.get(
                "image_caption", content_data.get("img_caption", [])
            )
            footnotes = content_data.get(
                "image_footnote", content_data.get("img_footnote", [])
            )
            section_path = content_data.get("_section_path", "")
            neighbor_text = content_data.get("_neighbor_text", "")

            modal_chunk = PROMPTS["image_chunk"].format(
                section_path=section_path if section_path else "None",
                neighbor_text=neighbor_text if neighbor_text else "None",
                image_path=image_path,
                captions=", ".join(captions) if captions else "None",
                footnotes=", ".join(footnotes) if footnotes else "None",
                enhanced_caption=enhanced_caption,
            )

            return await self._create_entity_and_chunk(
                modal_chunk,
                entity_info,
                file_path,
                batch_mode,
                doc_id,
                chunk_order_index,
            )

        except Exception as e:
            logger.error(f"Error processing image content: {e}")
            # Fallback processing
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"image_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "image",
                "summary": f"Image content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    def _parse_response(
        self, response: str, entity_name: str = None
    ) -> Tuple[str, Dict[str, Any]]:
        """Parse model response"""
        try:
            response_data = self._robust_json_parse(response)

            description = response_data.get("detailed_description", "")
            entity_data = response_data.get("entity_info", {})

            if not description or not entity_data:
                raise ValueError("Missing required fields in response")

            if not all(
                key in entity_data for key in ["entity_name", "entity_type", "summary"]
            ):
                raise ValueError("Missing required fields in entity_info")

            entity_data["entity_name"] = (
                entity_data["entity_name"] + f" ({entity_data['entity_type']})"
            )
            if entity_name:
                entity_data["entity_name"] = entity_name

            return description, entity_data

        except (json.JSONDecodeError, AttributeError, ValueError) as e:
            logger.error(f"Error parsing image analysis response: {e}")
            logger.debug(f"Raw response: {response}")
            cleaned = self._strip_thinking_tags(response)
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"image_{compute_mdhash_id(cleaned)}",
                "entity_type": "image",
                "summary": cleaned[:100] + "..." if len(cleaned) > 100 else cleaned,
            }
            return cleaned, fallback_entity


class TableModalProcessor(BaseModalProcessor):
    """Processor specialized for table content"""

    async def generate_description_only(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate table description and entity info only, without entity relation extraction.
        Used for batch processing stage 1.

        Args:
            modal_content: Table content to process
            content_type: Type of modal content ("table")
            item_info: Item information for context extraction
            entity_name: Optional predefined entity name

        Returns:
            Tuple of (enhanced_caption, entity_info)
        """
        try:
            # Parse table content (reuse existing logic)
            if isinstance(modal_content, str):
                try:
                    content_data = json.loads(modal_content)
                except json.JSONDecodeError:
                    content_data = {"table_body": modal_content}
            else:
                content_data = modal_content

            table_img_path = content_data.get("img_path")
            table_caption = normalize_caption_list(content_data.get("table_caption"))
            table_body = format_table_body(get_table_body(content_data))
            table_footnote = normalize_caption_list(content_data.get("table_footnote"))

            # Extract context for current item
            context = ""
            if item_info:
                context = self._get_context_for_item(item_info)

            # Build table analysis prompt with context
            if context:
                table_prompt = PROMPTS.get(
                    "table_prompt_with_context", PROMPTS["table_prompt"]
                ).format(
                    context=context,
                    entity_name=entity_name
                    if entity_name
                    else "descriptive name for this table",
                    table_img_path=table_img_path,
                    table_caption=table_caption if table_caption else "None",
                    table_body=table_body,
                    table_footnote=table_footnote if table_footnote else "None",
                )
            else:
                table_prompt = PROMPTS["table_prompt"].format(
                    entity_name=entity_name
                    if entity_name
                    else "descriptive name for this table",
                    table_img_path=table_img_path,
                    table_caption=table_caption if table_caption else "None",
                    table_body=table_body,
                    table_footnote=table_footnote if table_footnote else "None",
                )

            # Call LLM for table analysis
            response = await self.modal_caption_func(
                table_prompt,
                system_prompt=PROMPTS["TABLE_ANALYSIS_SYSTEM"],
            )

            # Parse response (reuse existing logic)
            enhanced_caption, entity_info = self._parse_table_response(
                response, entity_name
            )

            return enhanced_caption, entity_info

        except Exception as e:
            logger.error(f"Error generating table description: {e}")
            # Fallback processing
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"table_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "table",
                "summary": f"Table content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    async def process_multimodal_content(
        self,
        modal_content,
        content_type: str,
        file_path: str = "manual_creation",
        entity_name: str = None,
        item_info: Dict[str, Any] = None,
        batch_mode: bool = False,
        doc_id: str = None,
        chunk_order_index: int = 0,
    ) -> Tuple[str, Dict[str, Any]]:
        """Process table content with context support"""
        try:
            # Generate description and entity info
            enhanced_caption, entity_info = await self.generate_description_only(
                modal_content, content_type, item_info, entity_name
            )

            # Parse table content for building complete chunk
            if isinstance(modal_content, str):
                try:
                    content_data = json.loads(modal_content)
                except json.JSONDecodeError:
                    content_data = {"table_body": modal_content}
            else:
                content_data = modal_content

            table_img_path = content_data.get("img_path")
            table_caption = normalize_caption_list(content_data.get("table_caption"))
            table_body = format_table_body(get_table_body(content_data))
            table_footnote = normalize_caption_list(content_data.get("table_footnote"))

            # Build complete table content
            modal_chunk = PROMPTS["table_chunk"].format(
                table_img_path=table_img_path,
                table_caption=", ".join(table_caption) if table_caption else "None",
                table_body=table_body,
                table_footnote=", ".join(table_footnote) if table_footnote else "None",
                enhanced_caption=enhanced_caption,
            )

            return await self._create_entity_and_chunk(
                modal_chunk,
                entity_info,
                file_path,
                batch_mode,
                doc_id,
                chunk_order_index,
            )

        except Exception as e:
            logger.error(f"Error processing table content: {e}")
            # Fallback processing
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"table_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "table",
                "summary": f"Table content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    def _parse_table_response(
        self, response: str, entity_name: str = None
    ) -> Tuple[str, Dict[str, Any]]:
        """Parse table analysis response"""
        try:
            response_data = self._robust_json_parse(response)

            description = response_data.get("detailed_description", "")
            entity_data = response_data.get("entity_info", {})

            if not description or not entity_data:
                raise ValueError("Missing required fields in response")

            if not all(
                key in entity_data for key in ["entity_name", "entity_type", "summary"]
            ):
                raise ValueError("Missing required fields in entity_info")

            entity_data["entity_name"] = (
                entity_data["entity_name"] + f" ({entity_data['entity_type']})"
            )
            if entity_name:
                entity_data["entity_name"] = entity_name

            return description, entity_data

        except (json.JSONDecodeError, AttributeError, ValueError) as e:
            logger.error(f"Error parsing table analysis response: {e}")
            logger.debug(f"Raw response: {response}")
            cleaned = self._strip_thinking_tags(response)
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"table_{compute_mdhash_id(cleaned)}",
                "entity_type": "table",
                "summary": cleaned[:100] + "..." if len(cleaned) > 100 else cleaned,
            }
            return cleaned, fallback_entity


class EquationModalProcessor(BaseModalProcessor):
    """Processor specialized for equation content"""

    async def generate_description_only(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate equation description and entity info only, without entity relation extraction.
        Used for batch processing stage 1.

        Args:
            modal_content: Equation content to process
            content_type: Type of modal content ("equation")
            item_info: Item information for context extraction
            entity_name: Optional predefined entity name

        Returns:
            Tuple of (enhanced_caption, entity_info)
        """
        try:
            # Parse equation content (reuse existing logic)
            if isinstance(modal_content, str):
                try:
                    content_data = json.loads(modal_content)
                except json.JSONDecodeError:
                    content_data = {"equation": modal_content}
            else:
                content_data = modal_content

            equation_text, equation_format = get_equation_text_and_format(content_data)

            # Extract context for current item
            context = ""
            if item_info:
                context = self._get_context_for_item(item_info)

            # Build equation analysis prompt with context
            if context:
                equation_prompt = PROMPTS.get(
                    "equation_prompt_with_context", PROMPTS["equation_prompt"]
                ).format(
                    context=context,
                    equation_text=equation_text,
                    equation_format=equation_format,
                    entity_name=entity_name
                    if entity_name
                    else "descriptive name for this equation",
                )
            else:
                equation_prompt = PROMPTS["equation_prompt"].format(
                    equation_text=equation_text,
                    equation_format=equation_format,
                    entity_name=entity_name
                    if entity_name
                    else "descriptive name for this equation",
                )

            # Call LLM for equation analysis
            response = await self.modal_caption_func(
                equation_prompt,
                system_prompt=PROMPTS["EQUATION_ANALYSIS_SYSTEM"],
            )

            # Parse response (reuse existing logic)
            enhanced_caption, entity_info = self._parse_equation_response(
                response, entity_name
            )

            return enhanced_caption, entity_info

        except Exception as e:
            logger.error(f"Error generating equation description: {e}")
            # Fallback processing
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"equation_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "equation",
                "summary": f"Equation content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    async def process_multimodal_content(
        self,
        modal_content,
        content_type: str,
        file_path: str = "manual_creation",
        entity_name: str = None,
        item_info: Dict[str, Any] = None,
        batch_mode: bool = False,
        doc_id: str = None,
        chunk_order_index: int = 0,
    ) -> Tuple[str, Dict[str, Any]]:
        """Process equation content with context support"""
        try:
            # Generate description and entity info
            enhanced_caption, entity_info = await self.generate_description_only(
                modal_content, content_type, item_info, entity_name
            )

            # Parse equation content for building complete chunk
            if isinstance(modal_content, str):
                try:
                    content_data = json.loads(modal_content)
                except json.JSONDecodeError:
                    content_data = {"equation": modal_content}
            else:
                content_data = modal_content

            equation_text, equation_format = get_equation_text_and_format(content_data)

            # Build complete equation content
            modal_chunk = PROMPTS["equation_chunk"].format(
                equation_text=equation_text,
                equation_format=equation_format,
                enhanced_caption=enhanced_caption,
            )

            return await self._create_entity_and_chunk(
                modal_chunk,
                entity_info,
                file_path,
                batch_mode,
                doc_id,
                chunk_order_index,
            )

        except Exception as e:
            logger.error(f"Error processing equation content: {e}")
            # Fallback processing
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"equation_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "equation",
                "summary": f"Equation content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    def _parse_equation_response(
        self, response: str, entity_name: str = None
    ) -> Tuple[str, Dict[str, Any]]:
        """Parse equation analysis response with robust JSON handling"""
        try:
            response_data = self._robust_json_parse(response)

            description = response_data.get("detailed_description", "")
            entity_data = response_data.get("entity_info", {})

            if not description or not entity_data:
                raise ValueError("Missing required fields in response")

            if not all(
                key in entity_data for key in ["entity_name", "entity_type", "summary"]
            ):
                raise ValueError("Missing required fields in entity_info")

            entity_data["entity_name"] = (
                entity_data["entity_name"] + f" ({entity_data['entity_type']})"
            )
            if entity_name:
                entity_data["entity_name"] = entity_name

            return description, entity_data

        except (json.JSONDecodeError, AttributeError, ValueError) as e:
            logger.error(f"Error parsing equation analysis response: {e}")
            logger.debug(f"Raw response: {response}")
            cleaned = self._strip_thinking_tags(response)
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"equation_{compute_mdhash_id(cleaned)}",
                "entity_type": "equation",
                "summary": cleaned[:100] + "..." if len(cleaned) > 100 else cleaned,
            }
            return cleaned, fallback_entity


class GenericModalProcessor(BaseModalProcessor):
    """Generic processor for other types of modal content"""

    async def generate_description_only(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Generate generic modal description and entity info only, without entity relation extraction.
        Used for batch processing stage 1.

        Args:
            modal_content: Generic modal content to process
            content_type: Type of modal content
            item_info: Item information for context extraction
            entity_name: Optional predefined entity name

        Returns:
            Tuple of (enhanced_caption, entity_info)
        """
        try:
            # Extract context for current item
            context = ""
            if item_info:
                context = self._get_context_for_item(item_info)

            # Build generic analysis prompt with context
            if context:
                generic_prompt = PROMPTS.get(
                    "generic_prompt_with_context", PROMPTS["generic_prompt"]
                ).format(
                    context=context,
                    content_type=content_type,
                    entity_name=entity_name
                    if entity_name
                    else f"descriptive name for this {content_type}",
                    content=str(modal_content),
                )
            else:
                generic_prompt = PROMPTS["generic_prompt"].format(
                    content_type=content_type,
                    entity_name=entity_name
                    if entity_name
                    else f"descriptive name for this {content_type}",
                    content=str(modal_content),
                )

            # Call LLM for generic analysis
            response = await self.modal_caption_func(
                generic_prompt,
                system_prompt=PROMPTS["GENERIC_ANALYSIS_SYSTEM"].format(
                    content_type=content_type
                ),
            )

            # Parse response (reuse existing logic)
            enhanced_caption, entity_info = self._parse_generic_response(
                response, entity_name, content_type
            )

            return enhanced_caption, entity_info

        except Exception as e:
            logger.error(f"Error generating {content_type} description: {e}")
            # Fallback processing
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"{content_type}_{compute_mdhash_id(str(modal_content))}",
                "entity_type": content_type,
                "summary": f"{content_type} content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    async def process_multimodal_content(
        self,
        modal_content,
        content_type: str,
        file_path: str = "manual_creation",
        entity_name: str = None,
        item_info: Dict[str, Any] = None,
        batch_mode: bool = False,
        doc_id: str = None,
        chunk_order_index: int = 0,
    ) -> Tuple[str, Dict[str, Any]]:
        """Process generic modal content with context support"""
        try:
            # Generate description and entity info
            enhanced_caption, entity_info = await self.generate_description_only(
                modal_content, content_type, item_info, entity_name
            )

            # Build complete content
            modal_chunk = PROMPTS["generic_chunk"].format(
                content_type=content_type.title(),
                content=str(modal_content),
                enhanced_caption=enhanced_caption,
            )

            return await self._create_entity_and_chunk(
                modal_chunk,
                entity_info,
                file_path,
                batch_mode,
                doc_id,
                chunk_order_index,
            )

        except Exception as e:
            logger.error(f"Error processing {content_type} content: {e}")
            # Fallback processing
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"{content_type}_{compute_mdhash_id(str(modal_content))}",
                "entity_type": content_type,
                "summary": f"{content_type} content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    def _parse_generic_response(
        self, response: str, entity_name: str = None, content_type: str = "content"
    ) -> Tuple[str, Dict[str, Any]]:
        """Parse generic analysis response"""
        try:
            response_data = self._robust_json_parse(response)

            description = response_data.get("detailed_description", "")
            entity_data = response_data.get("entity_info", {})

            if not description or not entity_data:
                raise ValueError("Missing required fields in response")

            if not all(
                key in entity_data for key in ["entity_name", "entity_type", "summary"]
            ):
                raise ValueError("Missing required fields in entity_info")

            entity_data["entity_name"] = (
                entity_data["entity_name"] + f" ({entity_data['entity_type']})"
            )
            if entity_name:
                entity_data["entity_name"] = entity_name

            return description, entity_data

        except (json.JSONDecodeError, AttributeError, ValueError) as e:
            logger.error(f"Error parsing {content_type} analysis response: {e}")
            logger.debug(f"Raw response: {response}")
            cleaned = self._strip_thinking_tags(response)
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"{content_type}_{compute_mdhash_id(cleaned)}",
                "entity_type": content_type,
                "summary": cleaned[:100] + "..." if len(cleaned) > 100 else cleaned,
            }
            return cleaned, fallback_entity

# === Audio Modal Extractor ===
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".wma", ".aac", ".opus"}


def is_audio_file(file_path: str) -> bool:
    """Check if a file is a supported audio format."""
    return Path(file_path).suffix.lower() in AUDIO_EXTENSIONS


def audio_deps_available() -> bool:
    """Return True if the optional audio dependencies are importable."""
    return importlib.util.find_spec("faster_whisper") is not None


class AudioModalProcessor(BaseModalProcessor):
    """Processor for audio content using faster-whisper for transcription.

    Transcribes audio files into timestamped text segments, then processes
    them through LightRAG for knowledge graph construction and retrieval.

    Suitable for:
    - Meeting recordings
    - Phone call recordings
    - Podcasts and interviews
    - Lectures and presentations
    - Voice memos

    Example:
        >>> processor = AudioModalProcessor(
        ...     lightrag=rag_instance,
        ...     modal_caption_func=caption_func,
        ...     whisper_model="large-v3",
        ... )
        >>> result = await processor.process_multimodal_content(
        ...     modal_content={"audio_path": "/path/to/meeting.mp3"},
        ...     content_type="audio",
        ... )
    """

    def __init__(
        self,
        lightrag,
        modal_caption_func,
        context_extractor=None,
        whisper_model: str = None,
        whisper_device: str = "auto",
        whisper_compute_type: str = "auto",
        language: str = None,
        segment_min_length: int = 0,
    ):
        """Initialize audio processor.

        Args:
            lightrag: LightRAG instance
            modal_caption_func: Function for generating descriptions
            context_extractor: Context extractor instance
            whisper_model: Whisper model size (tiny/base/small/medium/large-v3)
                          Defaults to env WHISPER_MODEL or "base"
            whisper_device: Device for inference ("auto", "cpu", "cuda")
            whisper_compute_type: Compute type ("auto", "float16", "int8")
            language: Language code (e.g., "zh", "en"). None for auto-detect.
            segment_min_length: Minimum segment length in characters to keep.
                Defaults to 0 (keep every non-empty segment); raising it drops
                short utterances such as "Yes." or "Revenue grew 23%.", so only
                increase it when you explicitly want to filter noise.
        """
        super().__init__(lightrag, modal_caption_func, context_extractor)

        self.whisper_model_name = whisper_model or os.environ.get(
            "WHISPER_MODEL", "base"
        )
        self.whisper_device = whisper_device
        self.whisper_compute_type = whisper_compute_type
        self.language = language or os.environ.get("WHISPER_LANGUAGE", None)
        self.segment_min_length = segment_min_length
        self._whisper_model = None

    @property
    def whisper(self):
        """Lazy-load whisper model on first use."""
        if self._whisper_model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise ImportError(
                    "faster-whisper is required for audio processing. "
                    "Install it with: pip install dms-using-rag[audio] "
                    "or: pip install faster-whisper"
                )

            logger.info(
                f"Loading whisper model: {self.whisper_model_name} "
                f"(device={self.whisper_device})"
            )
            self._whisper_model = WhisperModel(
                self.whisper_model_name,
                device=self.whisper_device,
                compute_type=self.whisper_compute_type,
            )
        return self._whisper_model

    @staticmethod
    def _resolve_audio_path(modal_content) -> str:
        """Extract the audio path from dict/JSON/string modal content."""
        if isinstance(modal_content, str):
            try:
                content_data = json.loads(modal_content)
            except json.JSONDecodeError:
                return modal_content
        else:
            content_data = modal_content
        return content_data.get("audio_path") or content_data.get("img_path") or ""

    def transcribe(self, audio_path: str) -> List[Dict[str, Any]]:
        """Transcribe audio file to timestamped segments.

        Note: this is a blocking call; async callers should wrap it with
        ``asyncio.to_thread`` so it does not block the event loop.

        Args:
            audio_path: Path to the audio file

        Returns:
            List of segments with start, end (seconds) and text
        """
        if not Path(audio_path).exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        logger.info(f"Transcribing audio: {audio_path}")

        segments_iter, info = self.whisper.transcribe(
            audio_path,
            language=self.language,
            vad_filter=True,  # Filter out silence
            vad_parameters=dict(min_silence_duration_ms=500),
        )

        segments = []
        for segment in segments_iter:
            text = segment.text.strip()
            if len(text) >= self.segment_min_length:
                segments.append(
                    {
                        "start": segment.start,
                        "end": segment.end,
                        "text": text,
                    }
                )

        logger.info(
            f"Transcription complete: {len(segments)} segments, "
            f"language={info.language}, duration={info.duration:.1f}s"
        )
        return segments

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds to HH:MM:SS or MM:SS."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h}:{m:02d}:{s:02d}"
        return f"{m}:{s:02d}"

    def _segments_to_text(self, segments: List[Dict[str, Any]]) -> str:
        """Convert transcription segments to formatted text with timestamps."""
        lines = []
        for seg in segments:
            start_str = self._format_timestamp(seg["start"])
            end_str = self._format_timestamp(seg["end"])
            lines.append(f"[{start_str}-{end_str}] {seg['text']}")
        return "\n".join(lines)

    def _group_segments_by_tokens(
        self, segments: List[Dict[str, Any]]
    ) -> List[List[Dict[str, Any]]]:
        """Group ordered segments into windows bounded by the chunk token budget.

        Segments are never split mid-utterance, so timestamp alignment is kept.
        A single oversized segment becomes its own window.
        """
        if not segments:
            return []

        budget = self._chunk_token_budget()
        windows: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = []
        current_tokens = 0

        for seg in segments:
            seg_tokens = self._count_tokens(seg["text"])
            if current and current_tokens + seg_tokens > budget:
                windows.append(current)
                current = []
                current_tokens = 0
            current.append(seg)
            current_tokens += seg_tokens

        if current:
            windows.append(current)
        return windows

    async def generate_description_only(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Generate the full audio transcription and entity info (single description).

        Returns the whole recording as one description. For long recordings the
        batch pipeline uses :meth:`generate_chunk_sections` instead, which splits
        the transcription into multiple token-bounded chunks.

        Returns:
            Tuple of (transcription_text, entity_info)
        """
        try:
            audio_path = self._resolve_audio_path(modal_content)
            if not audio_path:
                raise ValueError(
                    f"No audio path provided in modal_content: {modal_content}"
                )

            segments = await asyncio.to_thread(self.transcribe, audio_path)
            if not segments:
                raise RuntimeError(f"No speech detected in audio: {audio_path}")

            transcription = self._segments_to_text(segments)

            filename = Path(audio_path).stem
            duration = segments[-1]["end"] if segments else 0
            entity_info = {
                "entity_name": entity_name if entity_name else f"audio_{filename}",
                "entity_type": "audio",
                "summary": (
                    f"Audio recording ({self._format_timestamp(duration)} duration). "
                    f"Transcription: {segments[0]['text'][:100]}..."
                    if segments
                    else "Empty audio"
                ),
            }

            return transcription, entity_info

        except Exception as e:
            logger.error(f"Error generating audio transcription: {e}")
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"audio_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "audio",
                "summary": f"Audio content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    @staticmethod
    def _section_entity_name(
        entity_name: str, filename: str, part: int, total: int
    ) -> str:
        """Build a unique entity name per section."""
        base = entity_name if entity_name else f"audio_{filename}"
        return base if total == 1 else f"{base}_part{part}"

    async def generate_chunk_sections(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> List[Dict[str, Any]]:
        """Transcribe the audio and split it into one or more token-bounded sections.

        Short recordings yield a single section (equivalent to the legacy single
        chunk). Long recordings are split into multiple ordered sections so the
        transcription is not stored as one oversized chunk.
        """
        try:
            audio_path = self._resolve_audio_path(modal_content)
            if not audio_path:
                raise ValueError(
                    f"No audio path provided in modal_content: {modal_content}"
                )

            segments = await asyncio.to_thread(self.transcribe, audio_path)
            if not segments:
                raise RuntimeError(f"No speech detected in audio: {audio_path}")

            filename = Path(audio_path).stem
            windows = self._group_segments_by_tokens(segments)
            total = len(windows)

            sections: List[Dict[str, Any]] = []
            for k, window in enumerate(windows, start=1):
                text = self._segments_to_text(window)
                start = window[0]["start"]
                end = window[-1]["end"]
                name = self._section_entity_name(entity_name, filename, k, total)
                part_label = "" if total == 1 else f" part {k}/{total}"
                entity_info = {
                    "entity_name": name,
                    "entity_type": "audio",
                    "summary": (
                        f"Audio recording{part_label} "
                        f"({self._format_timestamp(start)}-{self._format_timestamp(end)}). "
                        f"Transcription: {window[0]['text'][:100]}..."
                    ),
                }
                window_meta = (
                    None
                    if total == 1
                    else {"start": start, "end": end, "part": k, "total": total}
                )
                sections.append(
                    {
                        "description": text,
                        "entity_info": entity_info,
                        "window_meta": window_meta,
                    }
                )

            return sections

        except Exception as e:
            logger.error(f"Error generating audio sections: {e}")
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"audio_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "audio",
                "summary": f"Audio content: {str(modal_content)[:100]}",
            }
            return [
                {
                    "description": str(modal_content),
                    "entity_info": fallback_entity,
                    "window_meta": None,
                }
            ]

    @staticmethod
    def _build_audio_chunk(audio_path: str, section: Dict[str, Any]) -> str:
        """Format a single audio section into chunk text."""
        meta = section.get("window_meta")
        header = "[Audio Content]"
        if meta:
            header += f" — part {meta['part']}/{meta['total']}"
        return (
            f"{header}\n"
            f"Source: {audio_path}\n"
            f"Entity: {section['entity_info']['entity_name']}\n"
            f"Transcription:\n{section['description']}"
        )

    async def process_multimodal_content(
        self,
        modal_content,
        content_type: str,
        file_path: str = "manual_creation",
        entity_name: str = None,
        item_info: Dict[str, Any] = None,
        batch_mode: bool = False,
        doc_id: str = None,
        chunk_order_index: int = 0,
    ) -> Tuple[str, Dict[str, Any], List[Any]]:
        """Process audio content: transcribe and insert into knowledge graph.

        Long recordings produce multiple ordered chunks; each section is stored
        with a sequential ``chunk_order_index`` starting at the supplied value.

        Returns:
            Tuple of (primary_summary, primary_entity_info, all_chunk_results)
        """
        try:
            sections = await self.generate_chunk_sections(
                modal_content, content_type, item_info, entity_name
            )
            audio_path = self._resolve_audio_path(modal_content)

            all_chunk_results: List[Any] = []
            section_chunk_ids: List[str] = []
            primary_summary = None
            primary_entity = None

            for offset, section in enumerate(sections):
                modal_chunk = self._build_audio_chunk(audio_path, section)
                (
                    summary,
                    entity_ret,
                    chunk_results,
                ) = await self._create_entity_and_chunk(
                    modal_chunk,
                    section["entity_info"],
                    file_path,
                    batch_mode,
                    doc_id,
                    chunk_order_index + offset,
                )
                all_chunk_results.extend(chunk_results)
                if entity_ret.get("chunk_id"):
                    section_chunk_ids.append(entity_ret["chunk_id"])
                if primary_summary is None:
                    primary_summary = summary
                    primary_entity = entity_ret

            # Expose every section's chunk id so the caller can register them all
            if primary_entity is not None:
                primary_entity["chunk_ids"] = section_chunk_ids

            return primary_summary, primary_entity, all_chunk_results

        except Exception as e:
            logger.error(f"Error processing audio content: {e}")
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"audio_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "audio",
                "summary": f"Audio content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity, []

# === Video Modal Extractor ===
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv", ".flv", ".wmv", ".m4v"}


def _load_cv2():
    """Lazily import OpenCV so that importing this module does not require it."""
    try:
        import cv2
    except ImportError as e:
        raise ImportError(
            "opencv-python is required for video processing. "
            "Install it with: pip install dms-using-rag[video] "
            "or: pip install opencv-python"
        ) from e
    return cv2


def is_video_file(file_path: str) -> bool:
    """Check if a file is a supported video format."""
    return Path(file_path).suffix.lower() in VIDEO_EXTENSIONS


def video_deps_available() -> bool:
    """Return True if all optional video dependencies are importable."""
    return all(
        importlib.util.find_spec(mod) is not None
        for mod in ("cv2", "scenedetect", "moviepy", "faster_whisper")
    )


class VideoModalProcessor(BaseModalProcessor):
    """Processor for video content with visual + audio dual-channel analysis.

    Combines:
    - SceneDetect for intelligent scene boundary detection
    - OpenCV for keyframe extraction
    - VLM (via modal_caption_func) for visual description
    - faster-whisper for audio transcription
    - Timestamp-aligned merging of both channels

    Suitable for:
    - Meeting recordings (screen share + discussion)
    - Lectures and tutorials (slides + narration)
    - Product demos (UI + voiceover)
    - Surveillance / inspection videos (visual only)
    - Podcasts with video component

    Example:
        >>> processor = VideoModalProcessor(
        ...     lightrag=rag_instance,
        ...     modal_caption_func=caption_func,
        ...     whisper_model="large-v3",
        ... )
        >>> result = await processor.process_multimodal_content(
        ...     modal_content={"video_path": "/path/to/meeting.mp4"},
        ...     content_type="video",
        ... )
    """

    def __init__(
        self,
        lightrag,
        modal_caption_func,
        context_extractor=None,
        whisper_model: str = None,
        whisper_device: str = "auto",
        whisper_compute_type: str = "auto",
        language: str = None,
        min_scene_duration: float = 5.0,
        max_scenes: int = 50,
        scene_threshold: float = 27.0,
        max_windows: int = 100,
        audio_processor: "AudioModalProcessor" = None,
    ):
        """Initialize video processor.

        Args:
            lightrag: LightRAG instance
            modal_caption_func: Function for generating visual descriptions
            context_extractor: Context extractor instance
            whisper_model: Whisper model size (tiny/base/small/medium/large-v3)
            whisper_device: Device for inference ("auto", "cpu", "cuda")
            whisper_compute_type: Compute type ("auto", "float16", "int8")
            language: Language code for ASR (None for auto-detect)
            min_scene_duration: Minimum scene duration in seconds to keep
            max_scenes: Maximum scenes per window (controls chunk size, not a hard
                cap on the whole video — extra scenes spill into further windows)
            scene_threshold: ContentDetector threshold (lower = more sensitive)
            max_windows: Safety cap on the number of chunks produced for one video;
                if exceeded, scenes are redistributed into this many windows.
            audio_processor: Optional shared AudioModalProcessor to reuse a single
                whisper model when both audio and video processing are enabled.
        """
        super().__init__(lightrag, modal_caption_func, context_extractor)

        self.whisper_model_name = whisper_model or os.environ.get(
            "WHISPER_MODEL", "base"
        )
        self.whisper_device = whisper_device
        self.whisper_compute_type = whisper_compute_type
        self.language = language or os.environ.get("WHISPER_LANGUAGE", None)
        self.min_scene_duration = min_scene_duration
        self.max_scenes = max_scenes
        self.scene_threshold = scene_threshold
        self.max_windows = max_windows

        # Reuse a shared audio processor when provided, otherwise lazily create one.
        self._audio_processor = audio_processor

    @property
    def audio_processor(self) -> AudioModalProcessor:
        """Get or create audio processor for transcription (shares whisper model)."""
        if self._audio_processor is None:
            self._audio_processor = AudioModalProcessor(
                lightrag=self.lightrag,
                modal_caption_func=self.modal_caption_func,
                whisper_model=self.whisper_model_name,
                whisper_device=self.whisper_device,
                whisper_compute_type=self.whisper_compute_type,
                language=self.language,
                segment_min_length=0,
            )
        return self._audio_processor

    @staticmethod
    def _resolve_video_path(modal_content) -> str:
        """Extract the video path from dict/JSON/string modal content."""
        if isinstance(modal_content, str):
            try:
                content_data = json.loads(modal_content)
            except json.JSONDecodeError:
                return modal_content
        else:
            content_data = modal_content
        return content_data.get("video_path") or content_data.get("img_path") or ""

    def _detect_scenes(self, video_path: str) -> List[Tuple[float, float]]:
        """Detect scene boundaries using SceneDetect.

        Returns ALL scenes (no hard cap); window planning bounds the per-chunk
        scene count later. This is a blocking call; async callers wrap it with
        ``asyncio.to_thread``.

        Args:
            video_path: Path to video file

        Returns:
            List of (start_seconds, end_seconds) tuples
        """
        try:
            from scenedetect import detect, ContentDetector
        except ImportError:
            raise ImportError(
                "scenedetect is required for video processing. "
                "Install it with: pip install dms-using-rag[video] "
                "or: pip install scenedetect[opencv]"
            )

        scene_list = detect(
            video_path,
            ContentDetector(threshold=self.scene_threshold),
        )

        scenes = []
        for scene in scene_list:
            start = scene[0].get_seconds()
            end = scene[1].get_seconds()
            duration = end - start
            if duration >= self.min_scene_duration:
                scenes.append((start, end))

        # If no scenes detected (e.g. static video), treat as single scene
        if not scenes:
            cv2 = _load_cv2()
            cap = cv2.VideoCapture(video_path)
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            if fps > 0:
                total_duration = total_frames / fps
                scenes = [(0, total_duration)]

        return scenes

    def _extract_frame_at(self, video_path: str, timestamp: float) -> Optional[str]:
        """Extract a single frame at the given timestamp.

        Note: ``CAP_PROP_POS_FRAMES`` seeking snaps to the nearest keyframe for
        many codecs, so the captured frame may be slightly off ``timestamp``.
        This is an acceptable approximation for scene-level description.

        Args:
            video_path: Path to video file
            timestamp: Time in seconds

        Returns:
            Path to saved frame image, or None on failure
        """
        cv2 = _load_cv2()
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            cap.release()
            return None

        frame_num = int(timestamp * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            return None

        # Unique temp name so concurrent extractions never collide
        fd, frame_path = tempfile.mkstemp(suffix=".jpg", prefix="dms_using_rag_vframe_")
        os.close(fd)
        cv2.imwrite(frame_path, frame)
        return frame_path

    def _extract_audio_track(self, video_path: str) -> Optional[str]:
        """Extract audio track from video file.

        Args:
            video_path: Path to video file

        Returns:
            Path to extracted audio WAV file, or None if no audio
        """
        try:
            from moviepy import VideoFileClip
        except ImportError:
            raise ImportError(
                "moviepy is required for video audio extraction. "
                "Install it with: pip install dms-using-rag[video] "
                "or: pip install moviepy"
            )

        # Unique temp name so concurrent video processing never overwrites it
        fd, audio_path = tempfile.mkstemp(suffix=".wav", prefix="dms_using_rag_vaudio_")
        os.close(fd)

        try:
            clip = VideoFileClip(video_path)
            if clip.audio is None:
                clip.close()
                os.remove(audio_path)
                return None
            clip.audio.write_audiofile(audio_path, logger=None)
            clip.close()
            return audio_path
        except Exception as e:
            logger.warning(f"Failed to extract audio from {video_path}: {e}")
            if os.path.exists(audio_path):
                os.remove(audio_path)
            return None

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds to HH:MM:SS or MM:SS."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h}:{m:02d}:{s:02d}"
        return f"{m}:{s:02d}"

    def _get_transcript_in_range(
        self,
        transcript: List[Dict[str, Any]],
        start: float,
        end: float,
    ) -> str:
        """Get transcript text that falls within a time range."""
        texts = []
        for seg in transcript:
            # Include segment if it overlaps with the range
            if seg["end"] > start and seg["start"] < end:
                texts.append(seg["text"])
        return " ".join(texts).strip()

    async def _describe_scenes(
        self, video_path: str, scenes: List[Tuple[float, float]]
    ) -> List[Dict[str, Any]]:
        """Generate VLM descriptions for each scene with bounded concurrency.

        Args:
            video_path: Path to video file
            scenes: List of (start, end) tuples

        Returns:
            List of scene dicts with start, end, visual description (ordered)
        """
        concurrency = max(1, getattr(self.lightrag, "max_parallel_insert", 2))
        semaphore = asyncio.Semaphore(concurrency)

        async def describe_one(start: float, end: float) -> Dict[str, Any]:
            async with semaphore:
                mid_time = (start + end) / 2
                frame_path = await asyncio.to_thread(
                    self._extract_frame_at, video_path, mid_time
                )

                visual_desc = ""
                if frame_path:
                    try:
                        with open(frame_path, "rb") as f:
                            image_base64 = base64.b64encode(f.read()).decode("utf-8")

                        prompt = (
                            f"Describe this video frame in detail. "
                            f"This is from a video at approximately "
                            f"{self._format_timestamp(mid_time)}. "
                            f"Include: what is shown, any text/UI visible, "
                            f"people/objects present, and the overall context. "
                            f"If the frame is a solid color or otherwise minimal, "
                            f"still describe what is visible (e.g. the dominant color)."
                        )
                        visual_desc = await self.modal_caption_func(
                            prompt,
                            image_data=image_base64,
                            system_prompt=PROMPTS["IMAGE_ANALYSIS_SYSTEM"],
                        )
                    except Exception as e:
                        logger.warning(
                            f"Failed to describe frame at {mid_time:.1f}s: {e}"
                        )
                    finally:
                        if os.path.exists(frame_path):
                            os.remove(frame_path)

                return {"start": start, "end": end, "visual": visual_desc}

        results = await asyncio.gather(
            *(describe_one(start, end) for start, end in scenes),
            return_exceptions=True,
        )

        scene_segments = []
        for result in results:
            if isinstance(result, Exception):
                logger.warning(f"Scene description task failed: {result}")
                continue
            scene_segments.append(result)
        return scene_segments

    async def _transcribe_audio_track(self, video_path: str) -> List[Dict[str, Any]]:
        """Extract and transcribe the audio track once (off the event loop)."""
        audio_path = await asyncio.to_thread(self._extract_audio_track, video_path)
        if not audio_path:
            return []
        try:
            return await asyncio.to_thread(self.audio_processor.transcribe, audio_path)
        except Exception as e:
            logger.warning(f"Audio transcription failed: {e}")
            return []
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)

    def _merge_channels(
        self,
        visual_segments: List[Dict[str, Any]],
        audio_segments: List[Dict[str, Any]],
    ) -> str:
        """Merge visual and audio channels by timestamp alignment.

        Args:
            visual_segments: Scene descriptions with start/end/visual
            audio_segments: Transcription segments with start/end/text

        Returns:
            Formatted text with aligned visual + audio per scene
        """
        lines = []
        for vs in visual_segments:
            start_str = self._format_timestamp(vs["start"])
            end_str = self._format_timestamp(vs["end"])

            # Find audio transcript in this time range
            audio_text = self._get_transcript_in_range(
                audio_segments, vs["start"], vs["end"]
            )

            line = f"[{start_str}-{end_str}]"
            if vs.get("visual"):
                line += f" 画面：{vs['visual']}"
            if audio_text:
                line += f" | 语音：{audio_text}"

            # Only add if we have at least one channel
            if vs.get("visual") or audio_text:
                lines.append(line)

        return "\n\n".join(lines)

    def _plan_windows(
        self, visual_segments: List[Dict[str, Any]]
    ) -> List[List[Dict[str, Any]]]:
        """Group ordered scene descriptions into windows.

        A window is bounded by both ``max_scenes`` (scene count) and the chunk
        token budget. If the number of windows would exceed ``max_windows``, the
        scenes are redistributed evenly into ``max_windows`` groups so the chunk
        count stays bounded without dropping any scene.
        """
        if not visual_segments:
            return []

        budget = self._chunk_token_budget()
        windows: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = []
        current_tokens = 0

        for seg in visual_segments:
            seg_tokens = self._count_tokens(seg.get("visual", "") or "")
            too_many = len(current) >= self.max_scenes
            too_big = bool(current) and current_tokens + seg_tokens > budget
            if current and (too_many or too_big):
                windows.append(current)
                current = []
                current_tokens = 0
            current.append(seg)
            current_tokens += seg_tokens

        if current:
            windows.append(current)

        if self.max_windows and len(windows) > self.max_windows:
            logger.warning(
                f"Video produced {len(windows)} windows, exceeding max_windows="
                f"{self.max_windows}; redistributing {len(visual_segments)} scenes "
                f"into {self.max_windows} windows."
            )
            windows = self._redistribute(visual_segments, self.max_windows)

        return windows

    @staticmethod
    def _redistribute(
        items: List[Dict[str, Any]], groups: int
    ) -> List[List[Dict[str, Any]]]:
        """Split items into at most ``groups`` near-equal, order-preserving groups."""
        n = len(items)
        size = (n + groups - 1) // groups  # ceil
        return [items[i : i + size] for i in range(0, n, size)]

    async def generate_description_only(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Generate a single merged description for the whole video.

        For long videos the batch pipeline uses :meth:`generate_chunk_sections`
        instead, which splits the analysis into multiple ordered chunks.

        Returns:
            Tuple of (merged_description, entity_info)
        """
        try:
            video_path = self._resolve_video_path(modal_content)
            if not video_path:
                raise ValueError(
                    f"No video path provided in modal_content: {modal_content}"
                )
            if not Path(video_path).exists():
                raise FileNotFoundError(f"Video file not found: {video_path}")

            logger.info(f"Processing video: {video_path}")

            scenes = await asyncio.to_thread(self._detect_scenes, video_path)
            logger.info(f"Detected {len(scenes)} scenes")

            visual_segments = await self._describe_scenes(video_path, scenes)
            audio_segments = await self._transcribe_audio_track(video_path)

            merged_description = self._merge_channels(visual_segments, audio_segments)
            if not merged_description:
                merged_description = f"Video file: {Path(video_path).name}"

            filename = Path(video_path).stem
            total_duration = scenes[-1][1] if scenes else 0
            entity_info = {
                "entity_name": entity_name if entity_name else f"video_{filename}",
                "entity_type": "video",
                "summary": (
                    f"Video ({self._format_timestamp(total_duration)} duration, "
                    f"{len(scenes)} scenes). "
                    f"{merged_description[:150]}..."
                ),
            }

            return merged_description, entity_info

        except Exception as e:
            logger.error(f"Error generating video description: {e}")
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"video_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "video",
                "summary": f"Video content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity

    @staticmethod
    def _section_entity_name(
        entity_name: str, filename: str, part: int, total: int
    ) -> str:
        """Build a unique entity name per section."""
        base = entity_name if entity_name else f"video_{filename}"
        return base if total == 1 else f"{base}_part{part}"

    async def generate_chunk_sections(
        self,
        modal_content,
        content_type: str,
        item_info: Dict[str, Any] = None,
        entity_name: str = None,
    ) -> List[Dict[str, Any]]:
        """Analyze the video and split it into one or more ordered sections.

        Scene detection and audio transcription run once for the whole video;
        scenes are then grouped into windows (bounded by ``max_scenes`` and the
        token budget). Audio that extends past the last scene is appended to the
        final window as an audio-only row so nothing is dropped.
        """
        try:
            video_path = self._resolve_video_path(modal_content)
            if not video_path:
                raise ValueError(
                    f"No video path provided in modal_content: {modal_content}"
                )
            if not Path(video_path).exists():
                raise FileNotFoundError(f"Video file not found: {video_path}")

            logger.info(f"Processing video: {video_path}")

            scenes = await asyncio.to_thread(self._detect_scenes, video_path)
            if not scenes:
                raise RuntimeError(f"No scenes detected in video: {video_path}")
            logger.info(f"Detected {len(scenes)} scenes")

            visual_segments = await self._describe_scenes(video_path, scenes)
            audio_segments = await self._transcribe_audio_track(video_path)

            # Capture audio beyond the last visual scene as a trailing audio-only row
            if visual_segments and audio_segments:
                last_end = visual_segments[-1]["end"]
                tail = [a for a in audio_segments if a["start"] >= last_end]
                if tail:
                    visual_segments.append(
                        {"start": last_end, "end": tail[-1]["end"], "visual": ""}
                    )

            windows = self._plan_windows(visual_segments)
            total = len(windows)
            filename = Path(video_path).stem

            sections: List[Dict[str, Any]] = []
            for k, window in enumerate(windows, start=1):
                win_start = window[0]["start"]
                win_end = window[-1]["end"]
                text = self._merge_channels(window, audio_segments)
                if not text:
                    text = (
                        f"Video file: {Path(video_path).name} "
                        f"({self._format_timestamp(win_start)}-"
                        f"{self._format_timestamp(win_end)})"
                    )
                name = self._section_entity_name(entity_name, filename, k, total)
                part_label = "" if total == 1 else f" part {k}/{total}"
                entity_info = {
                    "entity_name": name,
                    "entity_type": "video",
                    "summary": (
                        f"Video{part_label} "
                        f"({self._format_timestamp(win_start)}-"
                        f"{self._format_timestamp(win_end)}, {len(window)} scenes). "
                        f"{text[:150]}..."
                    ),
                }
                window_meta = (
                    None
                    if total == 1
                    else {
                        "start": win_start,
                        "end": win_end,
                        "part": k,
                        "total": total,
                    }
                )
                sections.append(
                    {
                        "description": text,
                        "entity_info": entity_info,
                        "window_meta": window_meta,
                    }
                )

            return sections

        except Exception as e:
            logger.error(f"Error generating video sections: {e}")
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"video_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "video",
                "summary": f"Video content: {str(modal_content)[:100]}",
            }
            return [
                {
                    "description": str(modal_content),
                    "entity_info": fallback_entity,
                    "window_meta": None,
                }
            ]

    @staticmethod
    def _build_video_chunk(video_path: str, section: Dict[str, Any]) -> str:
        """Format a single video section into chunk text."""
        meta = section.get("window_meta")
        header = "[Video Content]"
        if meta:
            header += f" — part {meta['part']}/{meta['total']}"
        return (
            f"{header}\n"
            f"Source: {video_path}\n"
            f"Entity: {section['entity_info']['entity_name']}\n"
            f"Analysis:\n{section['description']}"
        )

    async def process_multimodal_content(
        self,
        modal_content,
        content_type: str,
        file_path: str = "manual_creation",
        entity_name: str = None,
        item_info: Dict[str, Any] = None,
        batch_mode: bool = False,
        doc_id: str = None,
        chunk_order_index: int = 0,
    ) -> Tuple[str, Dict[str, Any], List[Any]]:
        """Process video content: analyze and insert into knowledge graph.

        Long videos produce multiple ordered chunks; each section is stored with a
        sequential ``chunk_order_index`` starting at the supplied value.

        Returns:
            Tuple of (primary_summary, primary_entity_info, all_chunk_results)
        """
        try:
            sections = await self.generate_chunk_sections(
                modal_content, content_type, item_info, entity_name
            )
            video_path = self._resolve_video_path(modal_content)

            all_chunk_results: List[Any] = []
            section_chunk_ids: List[str] = []
            primary_summary = None
            primary_entity = None

            for offset, section in enumerate(sections):
                modal_chunk = self._build_video_chunk(video_path, section)
                (
                    summary,
                    entity_ret,
                    chunk_results,
                ) = await self._create_entity_and_chunk(
                    modal_chunk,
                    section["entity_info"],
                    file_path,
                    batch_mode,
                    doc_id,
                    chunk_order_index + offset,
                )
                all_chunk_results.extend(chunk_results)
                if entity_ret.get("chunk_id"):
                    section_chunk_ids.append(entity_ret["chunk_id"])
                if primary_summary is None:
                    primary_summary = summary
                    primary_entity = entity_ret

            # Expose every section's chunk id so the caller can register them all
            if primary_entity is not None:
                primary_entity["chunk_ids"] = section_chunk_ids

            return primary_summary, primary_entity, all_chunk_results

        except Exception as e:
            logger.error(f"Error processing video content: {e}")
            fallback_entity = {
                "entity_name": entity_name
                if entity_name
                else f"video_{compute_mdhash_id(str(modal_content))}",
                "entity_type": "video",
                "summary": f"Video content: {str(modal_content)[:100]}",
            }
            return str(modal_content), fallback_entity, []
