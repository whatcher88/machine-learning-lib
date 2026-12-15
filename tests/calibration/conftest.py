"""Only these tests should see the synthetic project exports."""

import sys
from pathlib import Path

import pytest

from machine_learning_lib.registry import Registry


@pytest.fixture
def synthetic_registry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    existing = set(sys.modules)
    yield Registry("synthetic_ml")
    for name in set(sys.modules) - existing:
        if name.split(".")[0] == "synthetic_ml":
            sys.modules.pop(name)
