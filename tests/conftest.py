"""Pytest setup: writable numba cache; `requires_assets` marker skipped without local models/data."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from src.api.template_crypto import TemplateCipher

# librosa's numba-jitted functions need a writable cache locator; sandboxes may lack one.
os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.mkdtemp(prefix="numba-cache-"))

REPO_ROOT = Path(__file__).resolve().parent.parent
# Gitignored local assets; absent in CI (a fresh checkout has neither).
LOCAL_ASSET_DIRS = ("pretrained_models", "data")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_assets: needs local pretrained_models/ and data/; skipped when either is missing (CI)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    missing = [d for d in LOCAL_ASSET_DIRS if not (REPO_ROOT / d).is_dir()]
    if not missing:
        return
    skip = pytest.mark.skip(reason=f"local assets missing: {', '.join(missing)}")
    for item in items:
        if "requires_assets" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def cipher() -> TemplateCipher:
    """Temporary random template key; tests never read the operator's key file."""
    return TemplateCipher(os.urandom(32))
