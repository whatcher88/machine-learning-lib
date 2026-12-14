import sys

import pytest

from machine_learning_lib.config import open_project


@pytest.fixture
def project(example_project, monkeypatch):
    """Make the copied consumer importable just as an editable install would."""
    monkeypatch.syspath_prepend(str(example_project / "src"))
    before = set(sys.modules)
    try:
        yield open_project(example_project)
    finally:
        for name in set(sys.modules) - before:
            if name.split(".")[0] in {"example_ml", "second_ml"}:
                del sys.modules[name]
