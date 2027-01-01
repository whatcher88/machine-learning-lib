"""Build the page from runs that the real tracker sent to a fake W&B."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from machine_learning_lib import cli
from machine_learning_lib.api import dashboard
from machine_learning_lib.config import ConfigError
from machine_learning_lib.dashboard import arrange, read_runs, render
from machine_learning_lib.dashboard.settings import directions
from machine_learning_lib.results._tables import canonical, digest


def boards(client, **options):
    rows, _ = read_runs(client, "team/shop")
    return arrange(rows, **options)


def ranks(board):
    return {run["id"]: run["rank"] for run in board["runs"]}


def test_runs_are_ranked_by_the_saved_decision(client, add):
    add("second", 2.0)
    add("best", 1.0)
    add("check", 0.1, eligible=False, reason="opted_out")
    add("other-rules", 0.2, key="older-rules")
    add("latest", 3.0)
    (board,) = boards(client)
    assert ranks(board) == {
        "best": 1, "second": 2, "latest": 3, "check": None, "other-rules": None,
    }
    reasons = {run["id"]: run["reason"] for run in board["runs"]}
    assert reasons["check"] == "opted_out" and reasons["other-rules"] == "incompatible"
    assert reasons["best"] is None
    assert (board["metric"], board["direction"], board["problem"]) == ("units_mae", "min", "regression")


def test_higher_scores_win_when_the_metric_is_maximized(client, add):
    for run_id, value in (("low", 0.6), ("high", 0.9)):
        add(run_id, value, optimize="roc_auc", direction="max")
    assert ranks(boards(client)[0]) == {"high": 1, "low": 2}


def test_equal_scores_share_a_rank_unless_a_tie_break_separates_them(client, add):
    add("a", 1.0, metrics={"test/r2": 0.5})
    add("b", 1.0, metrics={"test/r2": 0.7})
    add("c", 2.0, metrics={"test/r2": 0.9})
    assert ranks(boards(client)[0]) == {"a": 1, "b": 1, "c": 3}
    client.runs_by_id.clear()
    for run_id, r2 in (("d", 0.5), ("e", 0.7)):
        add(run_id, 1.0, metrics={"test/r2": r2}, tie_break=["r2"])
    assert ranks(boards(client)[0]) == {"e": 1, "d": 2}


def test_leaderboards_and_versions_are_never_mixed(client, add):
    add("units-old", 1.0, version=1)
    add("units-new", 2.0, version=2)
    add("sale", 0.4, leaderboard="sale")
    found = boards(client, rules={"units": {"reference": "base"}})
    assert [(b["name"], b["version"], ranks(b)) for b in found] == [
        ("sale", 1, {"sale": 1}),
        ("units", 2, {"units-new": 1}),
        ("units", 1, {"units-old": 1}),
    ]
    assert [b["baseline_run_id"] for b in found] == [None, "units-new", "units-old"]


def test_every_task_is_kept_even_without_a_leaderboard(client, add):
    add("fit", 1.0)
    for task in ("cross_validation", "evaluate", "tune", "validation_curves"):
        add(task, 0.5, task=task, eligible=False, reason="task_not_ranked")
    add("loose", 0.1, leaderboard=None, version=None, eligible=False, task="learning_curves")
    found = {b["name"]: b for b in boards(client)}
    tasks = {name: {r["record"]["task"] for r in board["runs"]} for name, board in found.items()}
    assert tasks == {
        "units": {"train", "cross_validation", "evaluate", "tune", "validation_curves"},
        None: {"learning_curves"},
    }
    assert ranks(found["units"])["fit"] == 1
    assert found[None]["runs"][0]["reason"] == "no_leaderboard"


def test_changed_and_unfinished_copies_have_no_rank(client, add):
    add("good", 2.0)
    add("edited", 1.0).summary["headline/value"] = 0.0
    late = add("late", 1.5)
    late.summary = {"_runtime": 1}  # W&B lists a run some seconds before its summary.
    (board,) = boards(client)
    assert ranks(board)["good"] == 1
    states = {run["id"]: (run["state"], run["reason"]) for run in board["runs"]}
    assert states["late"] == ("pending", "running")
    assert states["edited"] == ("disputed", "disputed")
    shown = next(run for run in board["runs"] if run["id"] == "edited")
    assert shown["rank"] is None and shown["record"]["metrics"] == {}


def test_a_run_of_another_tool_never_stops_the_page(client, add):
    add("one", 1.0)
    alone = boards(client)
    fake_run = type(client.runs_by_id["one"])
    for run_id, config in (
        ("number", {"segments": "3"}),
        ("list", {"segments": "[1, 2]"}),
        ("flag", {"record": "true"}),
    ):
        options = {"id": run_id, "name": run_id, "group": None, "job_type": None}
        client.runs_by_id[run_id] = fake_run({**options, "config": config})
    rows, others = read_runs(client, "team/shop")
    assert [row["record"]["run_id"] for row in rows] == ["one"] and others == 3
    assert boards(client) == alone


def test_curves_skip_table_rows_and_repeated_iterations(client, add, history):
    importance = pd.DataFrame(
        {
            "feature": ["price", "visits"] * 2,
            "scale": "percent",
            "value": [80.0, 20.0, 60.0, 40.0],
            "fold": [0, 0, 1, 1],
        }
    )
    run = add("one", 1.0, tables={"training_history": history(), "feature_importance": importance})
    run.rows.insert(0, {"iteration": 1, "curves/train/MAE": 99.0})
    run.rows.append({"iteration": 4, "curves/train/MAE": float("nan")})
    (shown,) = boards(client)[0]["runs"]
    assert shown["curves"] == [
        {"fit": "", "split": "train", "metric": "MAE", "x": [1, 2, 3], "y": [1.0, 2.0, 3.0]},
        {"fit": "", "split": "validation", "metric": "MAE", "x": [1, 2, 3], "y": [2.0, 3.0, 4.0]},
    ]
    assert shown["importance"] == {"scale": "percent", "values": {"price": 70.0, "visits": 30.0}}


def test_each_fold_keeps_its_curve_when_one_stops_early(client, add, history):
    table = pd.concat([history(3), history(2).assign(fold=1)])
    add("one", 1.0, tables={"training_history": table.reset_index(drop=True)})
    (shown,) = boards(client)[0]["runs"]
    train = {c["fit"]: c["x"] for c in shown["curves"] if c["split"] == "train"}
    assert train == {"train/fold-0": [1, 2, 3], "train/fold-1": [1, 2]}


def test_folds_tell_how_many_rows_were_scored(client, add):
    add("single", 1.0)
    assert boards(client)[0]["test_rows"] is None
    folds = pd.DataFrame({"point_id": "all", "fold": [0, 1], "test_rows": 22, "test/units_mae": [1.0, 3.0]})
    add("cv", 2.0, tables={"folds": folds})
    (board,) = boards(client)
    assert board["test_rows"] == 22
    cv = next(run for run in board["runs"] if run["id"] == "cv")
    assert [row["test/units_mae"] for row in cv["folds"]] == [1.0, 3.0]


def test_an_unreadable_detail_is_named_and_keeps_the_scores(client, add):
    folds = pd.DataFrame({"point_id": "all", "fold": [0], "test/units_mae": [1.0]})
    add("one", 1.0, tables={"folds": folds}).files.clear()
    (shown,) = boards(client)[0]["runs"]
    assert shown["rank"] == 1 and shown["folds"] == []
    assert shown["missing"] == ["folds (KeyError)"]


def test_findings_belong_to_their_run(client, add):
    add("one", 1.0)
    add("two", 2.0, experiment="exp-two")
    add.finding("two", finding_id="first", conclusion="Worse")
    add.finding("two", finding_id="fixed", conclusion="Still worse", supersedes="first")
    (board,) = boards(client)
    assert len(board["runs"]) == 2
    findings = {run["id"]: run["findings"] for run in board["runs"]}
    assert findings["one"] == []
    assert {f["conclusion"]: f["superseded"] for f in findings["two"]} == {
        "Worse": True, "Still worse": False,
    }
    trials = {trial["id"]: trial for trial in board["experiments"]}
    assert trials["exp-two"]["run_ids"] == ["two"]
    assert trials["exp-two"]["hypotheses"] == ["Does it help?"]


def test_settings_name_the_learning_rate_that_was_used(client, add):
    add("one", 1.0, learning_rate=0.03)
    (shown,) = boards(client)[0]["runs"]
    rows = {(r["group"], r["name"]): r for r in shown["settings"]}
    assert rows["Model", "learning_rate"]["value"] == 0.03 and rows["Model", "learning_rate"]["used"]
    assert not rows["Training", "learning_rate"]["used"] and rows["Training", "seed"]["used"]
    assert rows["Features", "features"]["value"] == ["visits", "price"]
    assert rows["Scoring", "metrics"]["value"] == ["mae", "r2"]


def test_repeated_configs_get_different_names(client, add):
    add("first", 1.0)
    add("again", 1.0)
    add("folds", 1.0, task="cross_validation")
    labels = {run["id"]: run["label"] for run in boards(client)[0]["runs"]}
    assert labels == {"first": "base", "again": "base #2", "folds": "base, cross validation"}


def test_page_is_one_private_file_without_requests(client, add, tmp_path, page_data):
    add("one", 1.0)
    add.finding("one", finding_id="note", conclusion="</script><script>alert(1)</script>")
    client.runs_by_id["foreign"] = type(client.runs_by_id["one"])(
        {"id": "foreign", "name": "x", "group": None, "job_type": None, "config": {}}
    )
    target = tmp_path / "out" / "board.html"
    body = dashboard(wandb="team/shop", output=target, client=client)
    assert body["path"] == str(target) and body["other_runs"] == 1 and body["warnings"] == []
    assert body["leaderboards"] == [
        {"name": "units", "project": "example", "version": 1, "runs": 1, "ranked": 1}
    ]
    text = target.read_text()
    assert text.count("<script") == 2 and "alert(1)" in text
    assert not any(part in text for part in ("https://", "src=", "@import", "fetch("))
    assert "/*DATA*/" not in text and target.stat().st_mode & 0o077 == 0
    finding = page_data(target)["boards"][0]["runs"][0]["findings"][0]
    assert finding["conclusion"] == "</script><script>alert(1)</script>"
    # A second build replaces the page.
    assert dashboard(wandb="team/shop", output=target, client=client)["path"] == str(target)


def test_markers_inside_the_data_are_left_alone():
    page = render({"source": "/*SCRIPT*/ and /*STYLE*/", "boards": []})
    assert '"source":"/*SCRIPT*/ and /*STYLE*/"' in page


SHARED = """
models:
  first: {project_name: first}
  second: {project_name: second}
profiles: {local: {backend: local}}
results: {path: .ml/runs.duckdb}
"""


def test_one_page_covers_the_models_that_share_a_settings_file(client, add, tmp_path, page_data):
    add("one", 1.0)
    (tmp_path / "mlproject.yaml").write_text(
        SHARED + "tracking: {provider: wandb, entity: team, project: shop}\n"
    )
    (tmp_path / "first").mkdir()
    (tmp_path / "leaderboards").mkdir()
    (tmp_path / "leaderboards/units.yaml").write_text("name: units\nversion: 1\nreference: base\n")
    for folder in (tmp_path, tmp_path / "first"):
        body = dashboard(project=folder, client=client)
        assert body["path"] == str(tmp_path / ".ml/dashboard.html")
        assert page_data(body["path"])["boards"][0]["baseline_run_id"] == "one"


def test_a_folder_with_its_own_wandb_project_writes_its_own_page(client, add, tmp_path):
    add("one", 1.0)
    settings = SHARED.replace("first: {project_name: first}", "first: {project_name: shop}")
    (tmp_path / "mlproject.yaml").write_text(
        settings + "tracking: {provider: wandb, entity: team}\n"
    )
    (tmp_path / "first").mkdir()
    body = dashboard(project=tmp_path / "first", client=client)
    assert body["path"] == str(tmp_path / "first/.ml/dashboard.html")
    assert not (tmp_path / ".ml").exists()


def folder_board(notes):
    return f"name: units\nversion: 1\nreference: base\nnotes: {notes}\n"


def test_the_page_reads_the_leaderboard_file_of_each_folder(client, add, tmp_path, page_data):
    """The runs of the fake W&B belong to the project example, which is the first folder here."""
    add("one", 1.0)
    settings = SHARED.replace("first: {project_name: first}", "first: {project_name: example}")
    (tmp_path / "mlproject.yaml").write_text(
        settings + "tracking: {provider: wandb, entity: team, project: shop}\n"
    )
    for folder in ("first", "second", "leaderboards"):
        (tmp_path / folder).mkdir()
    # Two folders may use the same name. A shared file with that name loses to the folder's.
    (tmp_path / "leaderboards/units.yaml").write_text(folder_board("Shared."))
    (tmp_path / "first/leaderboard.yaml").write_text(folder_board("First."))
    (tmp_path / "second/leaderboard.yaml").write_text(folder_board("Second."))
    for folder in (tmp_path, tmp_path / "first", tmp_path / "second"):
        body = dashboard(project=folder, client=client)
        assert page_data(body["path"])["boards"][0]["rules"]["notes"] == "First."
    (tmp_path / "first/leaderboard.yaml").unlink()
    body = dashboard(project=tmp_path / "first", client=client)
    assert page_data(body["path"])["boards"][0]["rules"]["notes"] == "Shared."


def test_the_page_reads_the_file_of_a_folder_with_its_own_settings(client, add, tmp_path, page_data):
    add("one", 1.0)
    (tmp_path / "mlproject.yaml").write_text(
        "project_name: example\nprofiles: {local: {backend: local}}\n"
        "tracking: {provider: wandb, entity: team, project: shop}\n"
    )
    (tmp_path / "leaderboard.yaml").write_text(folder_board("Alone."))
    body = dashboard(project=tmp_path, client=client)
    assert page_data(body["path"])["boards"][0]["rules"]["notes"] == "Alone."


def test_missing_or_malformed_source_is_explained(client, tmp_path):
    (tmp_path / "mlproject.yaml").write_text(SHARED)
    with pytest.raises(ConfigError, match="add a tracking section"):
        dashboard(project=tmp_path, client=client)
    with pytest.raises(ValueError, match="ENTITY/PROJECT"):
        dashboard(wandb="shop", client=client)


def test_command_writes_and_opens_the_page(client, add, tmp_path, monkeypatch, capsys):
    import sys

    add("one", 1.0)
    monkeypatch.setitem(sys.modules, "wandb", client)
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    target = tmp_path / "board.html"
    arguments = ["dashboard", "--wandb", "team/shop", "--output", str(target), "--json"]
    assert cli.main(arguments) == 0 and opened == []
    assert json.loads(capsys.readouterr().out)["path"] == str(target)
    assert cli.main([*arguments, "--open"]) == 0 and opened == [target.as_uri()]


def test_ranks_match_the_local_leaderboard(example_project, tmp_path, monkeypatch, client):
    """The local database decides the order. The page must show the same one."""
    import os
    import sys

    import machine_learning_lib as ml

    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    monkeypatch.setitem(sys.modules, "wandb", client)
    with (example_project / "mlproject.yaml").open("a") as stream:
        stream.write("\ntracking: {provider: wandb, entity: team, project: shop}\n")
    project = ml.project(example_project)
    base = project.run("example.search", agent="one")
    project.run("example.search", task="cross_validation", agent="one")
    project.run("example.search", request_id="unranked", agent="one", log_to_leaderboard=False)
    local = ml.leaderboard("units", project=project)
    body = dashboard(project=example_project, client=client)
    assert body["warnings"] == []
    rows, _ = read_runs(client, "team/shop")
    (board,) = arrange(rows, rules={"units": {"reference": "example.search"}})
    assert ranks(board) == {row["run_id"]: row["rank"] for row in local["entries"]}
    assert board["baseline_run_id"] == local["baseline_run_id"] == base.run_id


RESULTS = {
    "validation_curves": {"curve"},
    "learning_curves": {"curve"},
    "time_learning_curves": {"curve"},
    "tune": {"trials"},
    "feature_selection": {"selection"},
    "adversarial_validation": {"diagnostics", "drift"},
}


def test_every_task_sends_what_it_found(example_project, tmp_path, monkeypatch, client):
    """Run the real tasks, so a renamed table or column cannot go unnoticed."""
    import os
    import sys

    import machine_learning_lib as ml

    pytest.importorskip("optuna")
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    monkeypatch.setitem(sys.modules, "wandb", client)
    with (example_project / "mlproject.yaml").open("a") as stream:
        stream.write("\ntracking: {provider: wandb, entity: team, project: shop}\n")
    project = ml.project(example_project)
    for task in RESULTS:
        project.run("example.search", task=task, agent="one", experiment_id="study")
    ml.finish_experiment("study", project=project, conclusion="Keep the default.")
    target = Path(os.environ.get("DASHBOARD_TEST_PAGE", tmp_path / "page.html"))
    assert dashboard(project=example_project, output=target, client=client)["warnings"] == []
    rows, _ = read_runs(client, "team/shop")
    runs = {r["record"]["task"]: r for r in rows if r["record"]["task"] != "experiment"}
    assert {task: set(run["results"]) for task, run in runs.items()} == RESULTS
    curve = runs["validation_curves"]["results"]["curve"]
    assert {"parameter", "value", "selected"} <= set(curve[0]) and len(curve) > 1
    assert "fraction" in runs["learning_curves"]["results"]["curve"][0]
    assert "window_days" in runs["time_learning_curves"]["results"]["curve"][0]
    assert "features" in runs["feature_selection"]["results"]["selection"][0]
    outcomes = [e["outcome"] for board in arrange(rows) for e in board["experiments"]]
    assert {o["conclusion"] for o in outcomes} == {"Keep the default."}


def test_equal_scores_go_in_the_order_they_finished(client, add):
    """They share a rank, and the page numbers them in this order."""
    for key in ("z-first", "a-second"):
        add(key, 0.5)
    add("best", 0.4)
    (board,) = arrange(read_runs(client, "team/shop")[0])
    assert [run["id"] for run in board["runs"]] == ["best", "z-first", "a-second"]
    assert [run["rank"] for run in board["runs"]] == [1, 2, 2]


def test_runs_without_a_leaderboard_are_kept_apart_by_kind_of_model():
    """Pilots of several models can share one project. Their metrics do not mix."""
    from machine_learning_lib.dashboard.boards import arrange as group

    def run(key, problem):
        record = {
            **dict.fromkeys(("headline", "leaderboard", "experiment_id", "hypothesis")),
            "run_id": key,
            "project_name": "shop",
            "template": key,
            "task": "train",
            "status": "completed",
            "started_at": "2026-01-01",
            "finished_at": "2026-01-01",
            "metrics": {},
        }
        extra = {"curves": [], "importance": None, "folds": [], "results": {}, "missing": []}
        return {"state": "verified", "record": record, "settings": {"problem": problem}, **extra}

    boards = group([run("a", "regression"), run("b", "binary"), run("c", "regression")])
    assert [(b["problem"], [r["id"] for r in b["runs"]]) for b in boards] == [
        ("binary", ["b"]),
        ("regression", ["a", "c"]),
    ]


def test_a_projects_own_metric_says_which_way_is_better(client, add):
    """The page has no list of project metrics, so each run brings the direction."""
    rules = {"ndcg_at_10": {"direction": "max"}, "cost_per_case": {"direction": "min"}}
    add("a", 0.4, optimize="ndcg_at_10", direction="max", definitions=rules)
    (board,) = arrange(read_runs(client, "team/shop")[0])
    assert board["directions"]["cost_per_case"] == "min"
    assert board["directions"]["ndcg_at_10"] == "max"
    assert not [row for row in board["runs"][0]["settings"] if "direction" in row["name"]]


def test_a_run_without_saved_directions_does_not_know_the_later_built_in_metrics():
    metrics = [{"name": name, "parameters": {}} for name in ("rmse", "wape", "bias")]
    # At that time these two names could only be metrics of the project.
    assert directions({"metrics": metrics}) == {"rmse": "min"}
    # A run that saved its directions keeps them, and bias has none to save.
    saved = {"rmse": "min", "wape": "max"}
    found = directions({"metrics": metrics, "directions": saved})
    assert found == {"rmse": "min", "wape": "max", "bias": None}


RULES = {
    "name": "units",
    "reference": "base",
    "version": 1,
    "checks": {"r2": {"min": 0.5}},
    "tie_within": 0.01,
    "notes": "The simplest model wins a tie.",
}


def test_the_page_shows_failed_checks_and_ties(client, add):
    for run_id, value, r2 in (("fails", 1.0, 0.1), ("a", 2.0, 0.6), ("b", 2.01, 0.6), ("c", 3.0, 0.6)):
        add(run_id, value, metrics={"test/r2": r2})
    add("check", 0.1, eligible=False, reason="opted_out")
    (board,) = boards(client, rules={"units": RULES})
    assert ranks(board) == {"fails": 1, "a": 2, "b": 3, "c": 4, "check": None}
    found = {run["id"]: (run.get("failed_checks"), run.get("tied_for_first")) for run in board["runs"]}
    assert found == {
        "fails": (["r2"], False), "a": ([], True), "b": ([], True), "c": ([], False),
        "check": (None, None),
    }
    assert board["rules"] == {name: RULES[name] for name in ("checks", "tie_within", "notes")}


def test_the_page_reads_a_file_with_blocks_as_its_checks(client, add):
    for run_id, value, r2 in (("fails", 1.0, 0.1), ("passes", 2.0, 0.6)):
        add(run_id, value, metrics={"test/r2": r2})
    blocks = {"name": "units", "version": 1, "reference": "base"}
    blocks.update(dataset={"source": {"uri": "rows.parquet"}})
    blocks.update(metrics={"primary": "units_mae", "auxiliary": ["r2"]})
    blocks.update(segments={"north": "region == 'north'"})
    blocks["gates"] = [{"metric": "r2", "min": 0.5}, {"metric": "r2", "segment": "north", "min": 0.4}]
    (board,) = boards(client, rules={"units": blocks})
    assert board["rules"] == {"checks": {"r2": {"min": 0.5}}}
    assert {run["id"]: run["failed_checks"] for run in board["runs"]} == {"fails": ["r2"], "passes": []}


def test_rules_only_apply_to_their_version(client, add):
    add("old", 1.0, version=1, metrics={"test/r2": 0.1})
    (board,) = boards(client, rules={"units": {**RULES, "version": 2}})
    assert board["rules"] is None and "failed_checks" not in board["runs"][0]


def test_a_discarded_experiment_loses_its_place(example_project, tmp_path, monkeypatch, client):
    """Its runs stay in the database and in W&B, but nobody should build on them."""
    import os
    import sys

    import machine_learning_lib as ml

    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    monkeypatch.setitem(sys.modules, "wandb", client)
    with (example_project / "mlproject.yaml").open("a") as stream:
        stream.write("\ntracking: {provider: wandb, entity: team, project: shop}\n")
    with (example_project / "leaderboards/units.yaml").open("a") as stream:
        stream.write("\nchecks: {units_mae: {max: 1000}}\nnotes: Read me first.\n")
    project = ml.project(example_project)
    base = project.run("example.search", agent="one", experiment_id="keep", hypothesis="It works.")
    wrong = project.run("example.search", task="cross_validation", agent="one", experiment_id="wrong")
    ml.finish_experiment("keep", project=project, conclusion="The model to beat.")
    ml.finish_experiment("wrong", project=project, conclusion="Do not use it.", status="abandoned")
    local = ml.leaderboard("units", project=project)
    kept, discarded = local["entries"]
    assert (kept["run_id"], kept["rank"], kept["failed_checks"]) == (base.run_id, 1, [])
    assert (kept["experiment_status"], kept["conclusion"]) == ("completed", "The model to beat.")
    assert kept["hypothesis"] == "It works."
    assert (discarded["run_id"], discarded["rank"]) == (wrong.run_id, None)
    assert (discarded["eligible"], discarded["reason"]) == (False, "abandoned")
    assert discarded["conclusion"] == "Do not use it."
    assert local["rules"]["notes"] == "Read me first."
    assert local["agents"][0]["run_id"] == base.run_id and local["agents"][0]["attempts"] == 2
    target = tmp_path / "page.html"
    dashboard(project=example_project, output=target, client=client)
    (board,) = json.loads(target.read_text().split('id="data">', 1)[1].split("</script>", 1)[0])["boards"]
    assert ranks(board) == {base.run_id: 1, wrong.run_id: None}
    assert {run["id"]: run["reason"] for run in board["runs"]}[wrong.run_id] == "abandoned"
    assert board["rules"]["notes"] == "Read me first."


SHELF = {"empty_shelf": "stock <= 0"}
BLOCKS = {
    "name": "units", "version": 1, "reference": "base",
    "dataset": {"source": {"uri": "rows.parquet"}},
    "metrics": {"primary": "units_mae", "auxiliary": ["r2"]},
    "segments": SHELF,
    "gates": [{"metric": "r2", "segment": "empty_shelf", "min": 0.4}],
    "tie_within": 0.01,
}
NEW_KEYS = {"segments", "failed_segment_gates"}


def by_id(board):
    return {run["id"]: run for run in board["runs"]}


def add_reported(add):
    """Four ranked runs, one that is not ranked, and a report of all ranked ones but the last."""
    for run_id, value in (("first", 2.0), ("second", 2.01), ("third", 2.028), ("late", 3.0)):
        add(run_id, value, metrics={"test/r2": 0.6}, optimize="units_mae")
    add("check", 0.1, eligible=False, reason="opted_out")
    first = {"all": (5, 20.0, 16.0, {"units_mae": 2.0, "r2": 0.6}),
             "empty_shelf": (1, 2.0, 9.0, {"units_mae": 7.0, "r2": 0.1})}
    reports = {"first": add.segments("first", SHELF, first)}
    for run_id, value in (("second", 2.01), ("third", 2.028)):
        scores = {"all": (5, 20.0, 20.0, {"units_mae": value, "r2": 0.6}),
                  "empty_shelf": (0, None, None, {"units_mae": None, "r2": 0.5})}
        reports[run_id] = add.segments(run_id, SHELF, scores)
    return reports


def test_the_page_reads_the_reports_by_segment(client, add):
    add_reported(add)
    (board,) = boards(client, rules={"units": BLOCKS})
    assert ranks(board) == {"first": 1, "second": 2, "third": 3, "late": 4, "check": None}
    runs = by_id(board)
    # The first fails the gate on the segment, so the tie is measured from the second.
    assert runs["first"]["failed_segment_gates"] == [
        {"metric": "r2", "segment": "empty_shelf", "value": 0.1, "min": 0.4, "max": None}]
    assert [runs[key]["tied_for_first"] for key in ("first", "second", "third", "late")] == [False, True, True, False]
    assert runs["first"]["segments"] == {
        "all": {"rows": 5, "actual": 20.0, "predicted": 16.0, "metrics": {"units_mae": 2.0, "r2": 0.6}},
        "segments": {"empty_shelf": {"rows": 1, "actual": 2.0, "predicted": 9.0, "metrics": {"units_mae": 7.0, "r2": 0.1}}},
    }
    assert list(runs["first"]["segments"]["all"]["metrics"]) == ["units_mae", "r2"]
    # W&B has no report of the last one. It fails no gate, and the unranked run is not read at all.
    assert runs["late"]["segments"] is None and runs["late"]["failed_segment_gates"] == []
    assert not NEW_KEYS & set(runs["check"])
    shown = board["segments"]
    assert shown["names"] == [{"name": "empty_shelf", "condition": "stock <= 0"}]
    assert shown["metrics"] == ["units_mae", "r2"]
    assert shown["gates"] == [{"metric": "r2", "segment": "empty_shelf", "min": 0.4}]
    table = shown["tables"]["units_mae"]
    assert table["direction"] == "min" and [row["id"] for row in table["entries"]] == ["first", "second", "third"]
    assert table["entries"][0]["all"] == {"value": 2.0, "rows": 5, "best": True, "tied": False}
    assert table["entries"][1]["all"]["tied"] and not table["entries"][2]["all"]["tied"]
    assert table["entries"][0]["segments"]["empty_shelf"] == {"value": 7.0, "rows": 1, "best": True, "tied": False}
    assert table["entries"][1]["segments"]["empty_shelf"]["value"] is None
    assert table["not_scored"] == [{"id": "late", "reason": "not scored yet"}]
    assert len(board["runs"]) == 5  # The reports are not runs.


def test_the_page_has_the_views_of_the_scores_by_segment(client, add, tmp_path, page_data):
    add_reported(add)
    (tmp_path / "mlproject.yaml").write_text(
        "project_name: example\nprofiles: {local: {backend: local}}\n"
        "tracking: {provider: wandb, entity: team, project: shop}\n"
    )
    (tmp_path / "leaderboard.yaml").write_text(yaml.safe_dump(BLOCKS))
    body = dashboard(project=tmp_path, client=client)
    (board,) = page_data(body["path"])["boards"]
    assert board["segments"]["metrics"] == ["units_mae", "r2"]
    script = Path(body["path"]).read_text().split('id="data">', 1)[1].split("</script>", 1)[1]
    assert "By segment" in script and "Scores by segment" in script


def test_a_report_of_another_definition_is_not_read(client, add):
    add_reported(add)
    rules = {**BLOCKS, "segments": {**SHELF, "full_shelf": "stock > 0"}}
    (board,) = boards(client, rules={"units": rules})
    ranked = [run for run in board["runs"] if run["rank"] is not None]
    assert [(run["segments"], run["failed_segment_gates"]) for run in ranked] == [(None, [])] * 4
    assert [run["tied_for_first"] for run in ranked] == [True, True, False, False]
    for table in board["segments"]["tables"].values():
        assert table["entries"] == []
        assert [row["reason"] for row in table["not_scored"]] == ["not scored yet"] * 4


def test_a_report_that_is_not_verified_is_not_read(client, add):
    reports = add_reported(add)
    reports["first"].summary["record_sha256"] = "changed"
    reports["second"].summary = {"_runtime": 1}
    (board,) = boards(client, rules={"units": BLOCKS})
    runs = by_id(board)
    assert len(runs) == 5
    assert runs["first"]["segments"] is None and runs["second"]["segments"] is None
    assert runs["third"]["segments"] is not None
    assert [row["id"] for row in board["segments"]["tables"]["units_mae"]["entries"]] == ["third"]


PART = {"rows": 1, "actual": 1.0, "predicted": 1.0, "metrics": {"units_mae": 1.0}}


@pytest.mark.parametrize(
    "scores",
    [
        {},
        None,
        [PART],
        {"all": PART},
        {"all": PART, "segments": []},
        {"all": PART, "segments": {"empty_shelf": None}},
        {"all": {"metrics": {}}, "segments": {"empty_shelf": PART}},
        {"all": PART, "segments": {"empty_shelf": {**PART, "metrics": []}}},
        {"all": PART, "segments": {"empty_shelf": {**PART, "metrics": {"r2": "high"}}}},
    ],
)
def test_a_report_of_another_shape_is_not_read(client, add, scores):
    report = add_reported(add)["first"]
    record = {**json.loads(report.config["segments"]), "scores": scores}
    report.config["segments"] = canonical(record)
    report.summary["record_sha256"] = digest(record)
    (board,) = boards(client, rules={"units": BLOCKS})
    run = by_id(board)["first"]
    assert run["segments"] is None and run["failed_segment_gates"] == []
    assert board["segments"]["tables"]["r2"]["not_scored"][0] == {"id": "first", "reason": "not scored yet"}


def test_a_metric_that_a_run_did_not_measure_is_named(client, add):
    add("one", 2.0)
    part = (5, 20.0, 16.0, {"units_mae": 2.0})
    add.segments("one", SHELF, {"all": part, "empty_shelf": part})
    (board,) = boards(client, rules={"units": BLOCKS})
    tables = board["segments"]["tables"]
    assert [row["id"] for row in tables["units_mae"]["entries"]] == ["one"]
    assert tables["r2"]["entries"] == []
    assert tables["r2"]["not_scored"] == [{"id": "one", "reason": "the run did not measure r2"}]


@pytest.mark.parametrize(
    "rules",
    [
        None,
        {"units": RULES},
        {"units": {key: value for key, value in BLOCKS.items() if key not in ("segments", "gates")}},
        {"units": {**BLOCKS, "version": 2}},
    ],
)
def test_a_board_without_segments_gets_no_new_key(client, add, rules):
    add_reported(add)
    (board,) = boards(client, rules=rules)
    assert "segments" not in board and len(board["runs"]) == 5
    assert not any(NEW_KEYS & set(run) for run in board["runs"])


def test_the_page_gives_the_same_answers_as_the_commands(blocks, monkeypatch, client, page_data):
    import sys

    import machine_learning_lib as ml

    monkeypatch.setitem(sys.modules, "wandb", client)
    with (blocks / "mlproject.yaml").open("a") as stream:
        stream.write("\ntracking: {provider: wandb, entity: team, project: shop}\n")
    for name in ("low", "even"):
        ml.run(name, project=blocks)
    body = dashboard(project=blocks, client=client)
    (board,) = page_data(body["path"])["boards"]
    local = ml.leaderboard(project=blocks)
    assert ranks(board) == {row["run_id"]: row["rank"] for row in local["entries"]}
    runs = by_id(board)
    for row in local["entries"]:
        run = runs[row["run_id"]]
        assert run["tied_for_first"] == row["tied_for_first"]
        assert run["failed_segment_gates"] == [gate for gate in row["failed_gates"] if "segment" in gate]
    assert any(run["failed_segment_gates"] for run in runs.values())

    def cells(entries, key):
        return [(entry[key], entry["all"], entry["segments"]) for entry in entries]

    shown = board["segments"]["tables"]["rmse"]["entries"]
    assert cells(shown, "id") == cells(ml.segments(project=blocks)["entries"], "run_id")
    assert len(shown) == 2
    for entry in ml.segments(project=blocks, entry=list(runs))["entries"]:
        assert runs[entry["run_id"]]["segments"] == {key: entry[key] for key in ("all", "segments")}
