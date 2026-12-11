"""Semantic similarity vector search over indexed text and multimodal chunks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from lightrag import QueryParam


class VectorSearch:
    """Wrapper for semantic vector similarity retrieval via LightRAG."""

    def __init__(self, lightrag: Any, default_top_k: int = 10):
        self.lightrag = lightrag
        self.default_top_k = default_top_k

    async def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        only_need_context: bool = True,
        **kwargs,
    ) -> Any:
        """Run semantic similarity search (`naive` vector mode) against LightRAG."""
        param_kwargs: Dict[str, Any] = {
            "mode": "naive",
            "only_need_context": only_need_context,
            "top_k": top_k if top_k is not None else self.default_top_k,
        }
        param_kwargs.update(kwargs)
        query_param = QueryParam(**param_kwargs)
        return await self.lightrag.aquery(query, param=query_param)

    async def similarity_chunks(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Query the underlying `chunks_vdb` directly when available."""
        chunks_vdb = getattr(self.lightrag, "chunks_vdb", None)
        if chunks_vdb is None or not hasattr(chunks_vdb, "query"):
            return []
        k = top_k if top_k is not None else self.default_top_k
        results = await chunks_vdb.query(query, top_k=k)
        return list(results or [])


__all__ = ["VectorSearch"]
