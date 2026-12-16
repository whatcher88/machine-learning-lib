"""CLI charts are self-contained exports of either local data or one completed run."""

import json
import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib import charts
from machine_learning_lib.api.locations import result_store
from machine_learning_lib.cli import main

render = pytest.mark.skipif(find_spec("plotly") is None, reason="charts extra")


def command(capsys, *args, error=False):
    assert main(["chart", *args, "--json"]) == (2 if error else 0)
    out, err = capsys.readouterr()
    if error:
        assert not out
        return json.loads(err)["message"]
    assert len(out) < 5000
    return json.loads(out)


@pytest.fixture
def saved(example_project, example_request):
    store = result_store(ml.project(example_project))
    data = pd.DataFrame(
        {
            "fold": [1, 2],
            "point_id": ["p", "p"],
            "validation/units_mae": [0.5, 0.4],
            "test/units_mae": [0.4, 0.3],
            "id": ["private", "secret"],
        }
    )
    store.persist(
        "saved",
        replace(example_request, task="cross_validation"),
        ml.TaskResult(metrics={}, tables={"folds": data}, selected_point="p"),
    )
    return ["saved", "--project", str(example_project)]


def test_list(capsys, saved, monkeypatch):
    monkeypatch.setitem(sys.modules, "plotly", None)
    info = command(capsys, *saved, "--list")
    assert info["default"] == "cross_validation"
    assert info["charts"]["cross_validation"]["metrics"] == ["units_mae"]
    assert "id" not in info["tables"]["folds"]
    assert "training_history" in info["unavailable"]
    assert "Unknown chart" in command(capsys, "saved", "wrong", *saved[1:], error=True)


@render
@pytest.mark.parametrize("extension", ["csv", "parquet"])
def test_local(capsys, tmp_path, monkeypatch, extension):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ML_PROJECT", raising=False)
    data = pd.DataFrame(
        {
            "month": [1, 2],
            "actual": [42, 37],
            "forecast": [40, 38],
            "channel": ["web", "web"],
            "region": ["A", "B"],
            "private": ["no-copy-this"] * 2,
        }
    )
    path = tmp_path / ("monthly." + extension)
    if extension == "csv":
        data.to_csv(path, index=False)
    else:
        data.to_parquet(path, index=False)
    opts = [
        "--data",
        str(path),
        "--kind",
        "line",
        "--x",
        "month",
        "--y",
        "actual",
        "--y",
        "forecast",
        "--color",
        "channel",
        "--facet-col",
        "region",
        "--title",
        "Monthly sales",
        "--subtitle",
        "Online",
        "--caption",
        "Source file",
        "--format",
        "html",
    ]
    result = command(capsys, *opts)
    html = Path(result["files"]["html"])
    assert html.is_relative_to(tmp_path.resolve() / "exports" / "charts")
    assert "run_id" not in result and result["chart"] == "line"
    body = html.read_text()
    assert "no-copy-this" not in body
    for label in (
        "web · actual",
        "web · forecast",
        "Monthly sales",
        "Online",
        "Source file",
    ):
        assert label in body.replace(r"\u00b7", "·")
    assert command(capsys, *opts)["files"] != result["files"]
    assert html.exists()


@render
def test_run_and_table_exports(capsys, saved, monkeypatch):
    project = ml.project(Path(saved[-1]))
    before = ml.inspect_run("saved", project=project)

    def png(self):
        return b"png-bytes"

    monkeypatch.setattr(charts.ChartResult, "to_png", png)
    result = command(capsys, *saved)
    assert result["chart"] == "cross_validation" and result["tables"] == ["folds"]
    assert Path(result["files"]["png"]).read_bytes() == b"png-bytes"
    assert "secret" not in Path(result["files"]["html"]).read_text()
    args = [
        "saved",
        "table",
        *saved[1:],
        "--table",
        "folds",
        "--kind",
        "bar",
        "--x",
        "fold",
        "--y",
        "validation/units_mae",
    ]
    exported = command(capsys, *args, "--y", "test/units_mae", "--format", "html")
    assert set(exported["files"]) == {"html"}
    assert Path(exported["files"]["html"]).is_relative_to(
        project.root / "exports" / "saved" / "charts"
    )
    assert "Unknown columns" in command(capsys, *args, "--color", "id", error=True)
    assert ml.inspect_run("saved", project=project) == before


@render
def test_missing_png(capsys, saved, monkeypatch):
    def missing(self):
        raise charts.ImageUnavailable("Chrome required")

    monkeypatch.setattr(charts.ChartResult, "to_png", missing)
    exported = command(capsys, *saved)
    assert (
        set(exported["files"]) == {"html"} and "Chrome required" in exported["warnings"]
    )
    assert "Chrome required" in command(capsys, *saved, "--format", "png", error=True)
    assert (
        "Chrome required" not in command(capsys, *saved, "--format", "html")["warnings"]
    )


def test_invalid_requests(capsys, saved):
    assert "RUN_ID" in command(capsys, error=True)
    assert "--data" in command(capsys, *saved, "--data", "x.csv", error=True)
    assert "--kind" in command(capsys, "--data", "x.csv", error=True)
    assert "--list" in command(capsys, *saved, "--list", "--format", "png", error=True)
    assert "table" in command(capsys, *saved, "--x", "fold", error=True)
