"""Graph search: LightRAG local/global graph retrieval and multi-hop neighborhood traversal."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from lightrag import QueryParam


class GraphSearch:
    """Wrapper for knowledge-graph traversal and Cypher/local/global retrieval."""

    def __init__(self, lightrag: Any, default_top_k: int = 10, max_hops: int = 2):
        self.lightrag = lightrag
        self.default_top_k = default_top_k
        self.max_hops = max_hops

    async def search(
        self,
        query: str,
        mode: str = "local",
        top_k: Optional[int] = None,
        only_need_context: bool = True,
        **kwargs,
    ) -> Any:
        """Execute graph-aware retrieval (`local` or `global` mode) via LightRAG."""
        if mode not in {"local", "global", "hybrid", "mix"}:
            raise ValueError(f"Unsupported graph search mode: {mode}")
        param_kwargs: Dict[str, Any] = {
            "mode": mode,
            "only_need_context": only_need_context,
            "top_k": top_k if top_k is not None else self.default_top_k,
        }
        param_kwargs.update(kwargs)
        return await self.lightrag.aquery(query, param=QueryParam(**param_kwargs))

    async def get_neighbors(
        self, entity_name: str, depth: Optional[int] = None
    ) -> Dict[str, Any]:
        """Traverse multi-hop graph neighborhood around `entity_name`."""
        graph = getattr(self.lightrag, "chunk_entity_relation_graph", None)
        if graph is None:
            return {"seed": entity_name, "nodes": [], "edges": []}

        max_depth = max(1, depth if depth is not None else self.max_hops)
        visited: set[str] = {entity_name}
        frontier: List[str] = [entity_name]
        collected_nodes: List[Dict[str, Any]] = []
        collected_edges: List[Dict[str, Any]] = []

        for _ in range(max_depth):
            next_frontier: List[str] = []
            for node_id in frontier:
                if hasattr(graph, "get_node"):
                    node_data = await graph.get_node(node_id)
                    if node_data:
                        collected_nodes.append({"id": node_id, **node_data})
                if hasattr(graph, "get_node_edges"):
                    edges = await graph.get_node_edges(node_id) or []
                    for src, tgt in edges:
                        collected_edges.append({"src": src, "tgt": tgt})
                        neighbor = tgt if src == node_id else src
                        if neighbor not in visited:
                            visited.add(neighbor)
                            next_frontier.append(neighbor)
            if not next_frontier:
                break
            frontier = next_frontier

        return {
            "seed": entity_name,
            "nodes": collected_nodes,
            "edges": collected_edges,
        }

    @staticmethod
    def build_multihop_cypher(entity_name: str, max_hops: int = 2, limit: int = 25) -> str:
        """Build a parameterized Cypher multi-hop neighborhood query string."""
        hops = max(1, min(int(max_hops), 5))
        return (
            f"MATCH path = (n {{entity_id: $entity_name}})-[r*1..{hops}]-(m) "
            f"RETURN path LIMIT {int(limit)}"
        )


__all__ = ["GraphSearch"]
