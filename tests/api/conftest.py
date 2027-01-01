"""Two folders side by side for the tests of entries: example trains, final joins."""

import os
from dataclasses import dataclass
from pathlib import Path
from shutil import copytree, ignore_patterns

import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml

EXAMPLE = Path(__file__).parents[1] / "fixtures" / "example"
SETTINGS = "project_name: final\ntemplates: configs\nprofiles: {local: {backend: local}}\n"
JOIN = "chance * max(units, 1)"
# Two rows to train on, four of validation and eight of test, with a made-up answer.
PART = ["train"] * 2 + ["validation"] * 4 + ["test"] * 8
ANSWER = [1.0, 1.0, 0.5, 2.0, 0.0, 1.5, 2.5, 0.0, 1.0, 0.5, 0.0, 1.0, 2.0, 0.5]
SOURCE = {"uri": "rows.parquet", "test": "part == 'test'", "validation": "part == 'validation'"}
LABEL = {"definition": "answer", "dtype": "float"}
BOARD = {
    "name": "forecast",
    "version": 1,
    "reference": "flat",
    "dataset": {"source": SOURCE, "key": ["id"], "label": LABEL},
    "metrics": {"primary": "rmse", "auxiliary": ["bias"]},
}
FLAT = {
    "model_name": "flat",
    "profile": "local",
    "problem": "regression",
    "dataset": {
        "source": {**SOURCE, "train": "part == 'train'"},
        "key": ["id"],
        "features": ["flat"],
        "label": LABEL,
    },
    "pipeline": {"estimator": {"name": "finished_forecast"}},
    "trainer": {"seed": 1},
}


@dataclass
class Folders:
    """The project that joins, the two trained runs of the other one, and the rows by key."""

    final: object
    chance: object
    units: object
    cache: Path
    rows: pd.DataFrame
    join: str = JOIN

    @property
    def board(self) -> dict:
        """The leaderboard file of final, as it was written."""
        return BOARD

    def models(self) -> dict[str, str]:
        return {
            "chance": f"../example/{self.chance.run_id}",
            "units": f"../example/{self.units.run_id}",
        }

    def write_package(self, name: str, join: str = JOIN) -> Path:
        path = self.final.root / "packages" / f"{name}.yaml"
        path.write_text(yaml.safe_dump({"models": self.models(), "join": join}, sort_keys=False))
        return path

    def joined(self, part: str = "test", join: str = JOIN):
        """The rows of one part and what the two models joined give for them, opened directly."""
        rows = self.rows[self.rows["part"] == part]
        with ml.Package(
            models=self.models(), join=join, project=self.final, cache_dir=self.cache
        ) as direct:
            return rows, direct.predict(rows).fields

    @staticmethod
    def rmse(forecast, rows) -> float:
        return float(((forecast - rows["answer"]) ** 2).mean() ** 0.5)


@pytest.fixture(scope="session")
def entry_cache(tmp_path_factory):
    return Path(os.environ.get("ML_TEST_CACHE", tmp_path_factory.mktemp("entry-cache")))


@pytest.fixture(scope="session")
def trained_example(tmp_path_factory, entry_cache):
    """The example project with its two models, trained once for every test that enters them."""
    root = tmp_path_factory.mktemp("trained")
    example = copytree(EXAMPLE, root / "example", ignore=ignore_patterns("__pycache__"))
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("ML_PROJECT", raising=False)
        patch.delenv("WANDB_API_KEY", raising=False)
        project = ml.project(example)
        chance = project.run("example.baseline", request_id="chance", cache_dir=entry_cache)
        units = project.run("example.regression", request_id="units", cache_dir=entry_cache)
    return example, chance, units


@pytest.fixture
def folders(trained_example, tmp_path, monkeypatch, entry_cache) -> Folders:
    """A copy of the trained example, and next to it final with a leaderboard and a package file."""
    monkeypatch.delenv("ML_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("ML_CACHE_DIR", str(entry_cache))
    example, chance, units = trained_example
    copytree(example, tmp_path / "example")
    root = tmp_path / "final"
    (root / "configs").mkdir(parents=True)
    (root / "packages").mkdir()
    (root / "mlproject.yaml").write_text(SETTINGS)
    rows = pd.read_parquet(example / "data/rows.parquet").assign(answer=ANSWER, part=PART, flat=1.0)
    rows.to_parquet(root / "rows.parquet", index=False)
    (root / "leaderboard.yaml").write_text(yaml.safe_dump(BOARD))
    (root / "configs/flat.yaml").write_text(yaml.safe_dump(FLAT))
    found = Folders(ml.project(root), chance, units, entry_cache, rows.set_index("id"))
    found.write_package("c")
    return found
