from dataclasses import dataclass

from src.indexing.graph_extractor import BaseModalProcessor


@dataclass
class FakeLightRAG:
    text_chunks: object = None
    chunks_vdb: object = None
    entities_vdb: object = None
    relationships_vdb: object = None
    chunk_entity_relation_graph: object = None
    embedding_func: object = None
    llm_model_func: object = None
    llm_response_cache: object = None
    tokenizer: object = None
    working_dir: str = "workdir"

    def __post_init__(self):
        self.role_llm_funcs = {"default": object()}

    def _build_global_config(self):
        return {
            "working_dir": self.working_dir,
            "role_llm_funcs": self.role_llm_funcs,
        }


def test_base_modal_processor_uses_lightrag_runtime_global_config():
    lightrag = FakeLightRAG()

    processor = BaseModalProcessor(
        lightrag=lightrag,
        modal_caption_func=lambda *args, **kwargs: "",
    )

    assert processor.global_config["working_dir"] == "workdir"
    assert processor.global_config["role_llm_funcs"] is lightrag.role_llm_funcs
