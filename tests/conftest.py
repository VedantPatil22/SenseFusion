"""Shared pytest fixtures and markers.

Layers:
- tests/unit: one function or class at a time, no files and no network, each test well under 1 s.
- tests/integration: several modules together, the real data subset or the Streamlit app.
  Marked `integration` automatically. Tests that read data/ use the `require_data` fixture,
  which skips them when the subset is absent (for example on a fresh clone).
"""

from pathlib import Path

import pytest

from sensefusion import config as sf_config

INTEGRATION_DIR = Path(__file__).parent / "integration"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if INTEGRATION_DIR in Path(item.path).parents:
            item.add_marker(pytest.mark.integration)


@pytest.fixture
def require_data() -> None:
    if not sf_config.SUBSET_MANIFEST.exists():
        pytest.skip("dataset subset not present in data/")
