import asyncio
import types


def _load_batch_mixin(monkeypatch):
    from src.ingestion.loader import BatchMixin

    return BatchMixin


def test_process_folder_matches_extensions_case_insensitively(monkeypatch, tmp_path):
    batch_mixin = _load_batch_mixin(monkeypatch)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    upper_pdf = docs_dir / "REPORT.PDF"
    upper_pdf.write_bytes(b"pdf")

    class Harness(batch_mixin):
        def __init__(self):
            self.config = types.SimpleNamespace(
                parser_output_dir=str(tmp_path / "out"),
                parse_method="auto",
                supported_file_extensions=[".pdf"],
                recursive_folder_processing=True,
                max_concurrent_files=1,
            )
            self.logger = types.SimpleNamespace(
                info=lambda *args: None,
                warning=lambda *args: None,
                error=lambda *args: None,
            )
            self.processed = []

        async def _ensure_lightrag_initialized(self):
            return {"success": True}

        async def process_document_complete(self, file_path, **kwargs):
            self.processed.append(file_path)

    harness = Harness()
    asyncio.run(harness.process_folder_complete(str(docs_dir), display_stats=False))

    assert harness.processed == [str(upper_pdf)]
