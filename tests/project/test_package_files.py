"""A package file says which saved models to join and how, and nothing else."""

import pytest

from machine_learning_lib.config import ConfigError
from machine_learning_lib.config.packages import (
    is_package_name,
    package_names,
    read_package_file,
)


def write(project, name, text):
    folder = project.root / "packages"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.yaml").write_text(text)


def test_a_package_file_has_models_and_a_join(project):
    write(
        project,
        "c",
        "models:\n  chance: duckdb://results/a/model\n  units: duckdb://results/b/model\n"
        "join: 'chance * max(units, 1)'\n",
    )
    file = read_package_file(project, "c")
    assert list(file.models.items()) == [
        ("chance", "duckdb://results/a/model"),
        ("units", "duckdb://results/b/model"),
    ]
    assert file.join == "chance * max(units, 1)"
    assert file.name == "c"
    assert file.path == project.root / "packages" / "c.yaml"
    assert package_names(project) == ["c"]


def test_a_join_can_have_named_numbers_or_be_left_out(project):
    write(
        project,
        "b",
        "models: {chance: x, units: y}\n"
        "join:\n  formula: 'where(chance < sells_from, 0, units)'\n"
        "  parameters: {sells_from: 0.4}\n",
    )
    assert read_package_file(project, "b").join == {
        "formula": "where(chance < sells_from, 0, units)",
        "parameters": {"sells_from": 0.4},
    }
    write(project, "d", "models: {units: y}\n")
    assert read_package_file(project, "d").join is None
    assert package_names(project) == ["b", "d"]


@pytest.mark.parametrize(("text", "message"), [
    ("models: {units: a}\njoin: units\ndataset: {source: x}\n", "dataset"),
    ("join: units\n", "models"),
    ("models: {}\n", "models"),
    ("models: {units: 3}\n", "units"),
    ("models: [a, b]\n", "models"),
    ("models: {units: a}\njoin: {name: x}\n", "name"),
    ("models: {units: a}\njoin: 3\n", "join"),
    ("models: {units: a}\njoin: {formula: units, parameters: [1]}\n", "parameters"),
    ("models: {units: a}\nmodels: {units: b}\n", "models"),
    ("- units\n", "mapping"),
])
def test_a_wrong_package_file_names_the_file_and_the_key(project, text, message):
    write(project, "bad", text)
    with pytest.raises(ConfigError, match=f"bad.yaml(.|\n)*{message}"):
        read_package_file(project, "bad")


def test_a_missing_package_file_lists_the_ones_that_exist(project):
    write(project, "c", "models: {units: a}\n")
    with pytest.raises(ConfigError, match="no-such(.|\n)*c"):
        read_package_file(project, "no-such")
    for name in ("../c", "c.yaml", "a b", ""):
        with pytest.raises(ConfigError, match="name"):
            read_package_file(project, name)


def test_a_project_without_packages_has_none(project):
    assert package_names(project) == []


@pytest.mark.parametrize(("name", "expected"), [
    ("c", True), ("c-no-cutoffs", True), ("b.v2", True), ("2026_c", True),
    ("./c", False), ("../c", False), ("folder/c", False), ("c.tar.gz", False),
    ("c.yaml", False), ("c.json", False), ("duckdb://results/c/model", False),
    ("s3://bucket/c", False), ("a b", False), ("", False), (None, False),
])
def test_only_one_plain_word_is_the_name_of_a_package(name, expected):
    assert is_package_name(name) is expected
