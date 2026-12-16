"""Build a fresh local project from the library's synthetic sessions and unit components."""

import argparse
from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns

import numpy as np
import pandas as pd
import yaml


def prepare(root: Path) -> None:
    here = Path(__file__).resolve().parent
    fixtures = here.parents[1] / "tests/fixtures"
    example = fixtures / "example"
    rows = pd.read_parquet(fixtures / "visits/visits.parquet")
    # An order contains one guaranteed item and two independent 50% add-ons.
    # The visits fixture contains conversion outcomes but no observed basket size.
    rng = np.random.default_rng(7)
    rows["units"] = rows.converted * (1 + rng.binomial(2, 0.5, len(rows)))

    root.mkdir(parents=True, exist_ok=False)
    for folder in ("data", "templates", "leaderboards"):
        (root / folder).mkdir()
    rows.to_parquet(root / "data/sessions.parquet", index=False)
    copytree(example / "src", root / "src", ignore=ignore_patterns("__pycache__", ".DS_Store"))
    copyfile(example / "pyproject.toml", root / "pyproject.toml")
    project = yaml.safe_load((example / "mlproject.yaml").read_text())
    project["project_name"] = "storefront"
    (root / "mlproject.yaml").write_text(yaml.safe_dump(project, sort_keys=False))
    copyfile(here / "storefront.yaml", root / "templates/storefront.yaml")
    copyfile(here / "units.yaml", root / "leaderboards/units.yaml")
    copyfile(here / "native.py", root / "native.py")
    print(f"{len(rows)} sessions | {rows.converted.sum()} purchases | {rows.units.sum()} units")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new directory for the project")
    prepare(parser.parse_args().destination)
