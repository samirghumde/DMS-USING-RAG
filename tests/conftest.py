"""Pytest configuration ensuring project root and vendored LightRAG are importable."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENDOR_LIGHTRAG = PROJECT_ROOT / ".vendor" / "LightRAG-main"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if VENDOR_LIGHTRAG.is_dir() and str(VENDOR_LIGHTRAG) not in sys.path:
    sys.path.append(str(VENDOR_LIGHTRAG))
