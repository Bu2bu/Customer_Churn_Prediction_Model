"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from churn.synthetic import generate


@pytest.fixture(scope="session")
def synthetic_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Deterministic 4-file synthetic dataset with the real schema."""
    d = tmp_path_factory.mktemp("synthetic_raw")
    generate(d, n_rows=300, seed=42)
    return d
