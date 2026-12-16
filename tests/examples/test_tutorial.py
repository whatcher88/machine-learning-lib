"""The tutorial project's custom components, checked offline without downloading data."""

import sys
from pathlib import Path

import pandas as pd
import pytest

from machine_learning_lib.registry import Registry

TUTORIAL = Path(__file__).resolve().parents[2] / "examples/tutorial"


@pytest.fixture(autouse=True)
def tutorial_package(monkeypatch):
    monkeypatch.syspath_prepend(str(TUTORIAL / "src"))
    yield
    for name in [m for m in sys.modules if m.startswith("tutorial_ml")]:
        del sys.modules[name]


def test_title_and_family_size():
    from tutorial_ml.preprocessors import FamilySize, TitleFromName

    rows = pd.DataFrame(
        {
            "name": ["Mallet, Master. Andre", "Allen, Miss. Elisabeth Walton", "Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)"],
            "sibsp": [0, 0, 0],
            "parch": [2, 0, 0],
        },
        index=pd.Index([493, 1, 2], name="passenger_id"),
    )
    titles = TitleFromName().fit(rows[["name"]], None).transform(rows[["name"]])
    assert titles["title"].tolist() == ["Master", "Miss", "the Countess"]
    sizes = FamilySize().fit(rows[["sibsp", "parch"]], None).transform(rows[["sibsp", "parch"]])
    assert sizes["family_size"].tolist() == [3.0, 1.0, 1.0]


def test_deck_from_cabin():
    from tutorial_ml.processors import deck_from_cabin

    rows = pd.DataFrame({"cabin": ["C85", None, "T"]}, dtype="string")
    assert deck_from_cabin(rows)["deck"].tolist() == ["C", pd.NA, "T"]


def test_binary_accuracy():
    from tutorial_ml.metrics import binary_accuracy

    assert binary_accuracy(pd.Series([1, 0, 1, 1]), pd.Series([1, 0, 0, 1])) == 0.75


def test_components_are_discoverable_by_name():
    registry = Registry("tutorial_ml")
    for kind, name in [
        ("source", "titanic"),
        ("source", "house_prices"),
        ("processor", "deck_from_cabin"),
        ("preprocessor", "title_from_name"),
        ("preprocessor", "family_size"),
        ("metric", "binary_accuracy"),
    ]:
        assert registry.lookup(kind, name)
