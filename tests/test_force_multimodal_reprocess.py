"""Tests for the opt-in force_multimodal_reprocess feature.

This flag lets callers explicitly re-run multimodal (image/table/equation)
processing for a document that was already marked complete, which is useful
after swapping the underlying graph/vector storage backend (see
https://github.com/HKUDS/DMS USING RAG/issues/154). It defaults to False, so
existing callers see no behavior change.
"""

import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class InMemoryJsonStorage:
    def __init__(self, records=None):
        self.records = records or {}

    async def get_by_id(self, key):
        return self.records.get(key)

    async def upsert(self, data):
        for key, value in data.items():
            self.records[key] = value

    async def index_done_callback(self):
        return None


@pytest.fixture
def dms_using_rag_modules():
    import src.indexing.vector_indexer as processor_module
    import src.utils.config as base_module

    return types.SimpleNamespace(
        base=base_module,
        utils=processor_module,
        processor=processor_module,
    )


def _make_processor(processor_module, doc_status_records):
    class FakeDocStatusStorage:
        def __init__(self, records):
            self.records = records

        async def get_by_id(self, key):
            return self.records.get(key)

        async def upsert(self, data):
            for key, value in data.items():
                self.records[key] = value

        async def index_done_callback(self):
            return None

    class FakeLightRAG:
        def __init__(self, records):
            self.doc_status = FakeDocStatusStorage(records)

    class DummyProcessor(processor_module.ProcessorMixin):
        pass

    processor = DummyProcessor()
    processor.lightrag = FakeLightRAG(doc_status_records)
    processor.multimodal_status_cache = InMemoryJsonStorage()
    processor.logger = types.SimpleNamespace(
        info=lambda *args, **kwargs: None,
        warning=lambda *args, **kwargs: None,
        error=lambda *args, **kwargs: None,
        debug=lambda *args, **kwargs: None,
    )
    processor.callback_manager = None

    async def fake_ensure_lightrag_initialized():
        return {"success": True}

    processor._ensure_lightrag_initialized = fake_ensure_lightrag_initialized
    return processor


@pytest.mark.asyncio
async def test_default_behavior_still_skips_already_processed_document(
    dms_using_rag_modules,
):
    """Regression guard: without the new flag, nothing changes."""
    processor_module = dms_using_rag_modules.processor
    DocStatus = dms_using_rag_modules.base.DocStatus

    processor = _make_processor(
        processor_module,
        {
            "doc-image": {
                "status": DocStatus.PROCESSED,
                "multimodal_processed": True,
                "file_path": "figure.png",
            }
        },
    )

    called = {"batch": 0}

    async def fake_batch_type_aware(*args, **kwargs):
        called["batch"] += 1

    processor._process_multimodal_content_batch_type_aware = fake_batch_type_aware

    await processor._process_multimodal_content(
        [{"type": "image", "img_path": "figure.png"}],
        "figure.png",
        "doc-image",
    )

    assert called["batch"] == 0


@pytest.mark.asyncio
async def test_force_reprocess_bypasses_already_processed_check(dms_using_rag_modules):
    processor_module = dms_using_rag_modules.processor
    DocStatus = dms_using_rag_modules.base.DocStatus

    processor = _make_processor(
        processor_module,
        {
            "doc-image": {
                "status": DocStatus.PROCESSED,
                "multimodal_processed": True,
                "file_path": "figure.png",
            }
        },
    )

    called = {"batch": 0}

    async def fake_batch_type_aware(*args, **kwargs):
        called["batch"] += 1

    processor._process_multimodal_content_batch_type_aware = fake_batch_type_aware

    await processor._process_multimodal_content(
        [{"type": "image", "img_path": "figure.png"}],
        "figure.png",
        "doc-image",
        force_reprocess=True,
    )

    assert called["batch"] == 1
    # Reprocessing still (re)marks the document as complete.
    assert processor.lightrag.doc_status.records["doc-image"]["multimodal_processed"]


@pytest.mark.asyncio
async def test_process_document_complete_forwards_force_flag(
    dms_using_rag_modules, tmp_path
):
    processor_module = dms_using_rag_modules.processor

    processor = _make_processor(processor_module, {})
    processor.config = types.SimpleNamespace(
        parser_output_dir=str(tmp_path / "output"),
        parse_method="auto",
        display_content_stats=False,
        use_full_path=False,
        content_format="default",
    )

    async def fake_parse_document(
        file_path, output_dir, parse_method, display_stats, **kwargs
    ):
        return (
            [
                {
                    "type": "image",
                    "img_path": str(tmp_path / "figure.png"),
                    "page_idx": 0,
                }
            ],
            "doc-image",
        )

    seen_kwargs = {}

    async def fake_process_multimodal_content(
        multimodal_items, file_name, doc_id, **kwargs
    ):
        seen_kwargs.update(kwargs)

    processor.parse_document = fake_parse_document
    processor._process_multimodal_content = fake_process_multimodal_content

    await processor.process_document_complete(
        file_path=str(tmp_path / "figure.png"),
        doc_id="doc-image",
        file_name="figure.png",
        force_multimodal_reprocess=True,
    )

    assert seen_kwargs == {"force_reprocess": True}


@pytest.mark.asyncio
async def test_process_document_complete_defaults_force_flag_to_false(
    dms_using_rag_modules, tmp_path
):
    processor_module = dms_using_rag_modules.processor

    processor = _make_processor(processor_module, {})
    processor.config = types.SimpleNamespace(
        parser_output_dir=str(tmp_path / "output"),
        parse_method="auto",
        display_content_stats=False,
        use_full_path=False,
        content_format="default",
    )

    async def fake_parse_document(
        file_path, output_dir, parse_method, display_stats, **kwargs
    ):
        return (
            [
                {
                    "type": "image",
                    "img_path": str(tmp_path / "figure.png"),
                    "page_idx": 0,
                }
            ],
            "doc-image",
        )

    seen_kwargs = {}

    async def fake_process_multimodal_content(
        multimodal_items, file_name, doc_id, **kwargs
    ):
        seen_kwargs.update(kwargs)

    processor.parse_document = fake_parse_document
    processor._process_multimodal_content = fake_process_multimodal_content

    # force_multimodal_reprocess intentionally omitted here to prove the default
    # keeps callers that predate this feature working exactly as before.
    await processor.process_document_complete(
        file_path=str(tmp_path / "figure.png"),
        doc_id="doc-image",
        file_name="figure.png",
    )

    assert seen_kwargs == {"force_reprocess": False}


@pytest.mark.asyncio
async def test_insert_content_list_forwards_force_flag(dms_using_rag_modules, tmp_path):
    processor_module = dms_using_rag_modules.processor

    processor = _make_processor(processor_module, {})
    processor.config = types.SimpleNamespace(
        parser_output_dir=str(tmp_path / "output"),
        parse_method="auto",
        display_content_stats=False,
        use_full_path=False,
        content_format="default",
    )

    seen_kwargs = {}

    async def fake_process_multimodal_content(
        multimodal_items, file_name, doc_id, **kwargs
    ):
        seen_kwargs.update(kwargs)

    processor._process_multimodal_content = fake_process_multimodal_content

    await processor.insert_content_list(
        content_list=[
            {
                "type": "image",
                "img_path": str(tmp_path / "figure.png"),
                "page_idx": 0,
            }
        ],
        file_path="figure.png",
        doc_id="doc-image",
        force_multimodal_reprocess=True,
    )

    assert seen_kwargs == {"force_reprocess": True}


@pytest.mark.asyncio
async def test_update_doc_status_with_chunks_deduplicates_ids(dms_using_rag_modules):
    """Re-running processing for the same doc must not duplicate chunk ids
    in chunks_list/chunks_count, since chunk ids are content-derived and
    therefore identical across a force_reprocess run."""
    processor_module = dms_using_rag_modules.processor

    processor = _make_processor(
        processor_module,
        {
            "doc-1": {
                "chunks_list": ["chunk-a", "chunk-b"],
                "chunks_count": 2,
            }
        },
    )

    # First-time-like call with a brand new chunk id: appended normally.
    await processor._update_doc_status_with_chunks_type_aware("doc-1", ["chunk-c"])
    record = processor.lightrag.doc_status.records["doc-1"]
    assert record["chunks_list"] == ["chunk-a", "chunk-b", "chunk-c"]
    assert record["chunks_count"] == 3

    # Re-running with the same (deterministic) chunk ids must not duplicate them.
    await processor._update_doc_status_with_chunks_type_aware(
        "doc-1", ["chunk-a", "chunk-b", "chunk-c"]
    )
    record = processor.lightrag.doc_status.records["doc-1"]
    assert record["chunks_list"] == ["chunk-a", "chunk-b", "chunk-c"]
    assert record["chunks_count"] == 3
