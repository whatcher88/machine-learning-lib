"""Turn the parameters of a project's prepare() into terminal options."""

import argparse
import inspect
import sys
from contextlib import redirect_stdout
from types import NoneType, UnionType
from typing import Union, get_args, get_origin

from ..api.datasets import load_prepare, prepare_dataset
from ..api.projects import project as open_project
from ..config import ConfigError

TYPES = (str, int, float, bool)


def arguments(sub):
    sub.add_argument("operation", choices=("prepare",))


def _type(parameter):
    """Accept str, int, float and bool, each of them possibly optional."""
    kind = parameter.annotation
    if get_origin(kind) in (Union, UnionType):
        kinds = [k for k in get_args(kind) if k is not NoneType]
        kind = kinds[0] if len(kinds) == 1 else None
    if (
        kind not in TYPES
        or parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        or parameter.name in ("project", "json", "help")
    ):
        raise ConfigError(
            f"Unsupported parameter in prepare(): {parameter}. Annotate it as str, int, float "
            "or bool and do not name it project, json or help"
        )
    return kind


def _parser(prepare):
    about = inspect.getdoc(prepare) or prepare.__globals__["__doc__"]
    parser = argparse.ArgumentParser(
        prog="ml task prepare", description=about, allow_abbrev=False
    )
    parser.add_argument("--project", help="Folder with mlproject.yaml and dataset.py")
    for parameter in inspect.signature(prepare, eval_str=True).parameters.values():
        kind = _type(parameter)
        required = parameter.default is parameter.empty
        options = {"action": argparse.BooleanOptionalAction} if kind is bool else {"type": kind}
        if not required:
            options["default"] = parameter.default
            options["help"] = "default: %(default)s"
        flag = "--" + parameter.name.replace("_", "-")
        parser.add_argument(flag, dest=parameter.name, required=required, **options)
    return parser


def execute(kwargs, options):
    project = open_project(kwargs["project"])
    # Keep standard output for the result. The script can print its progress.
    with redirect_stdout(sys.stderr):
        prepare, script = load_prepare(project)
    parameters = vars(_parser(prepare).parse_args(options))
    del parameters["project"]
    with redirect_stdout(sys.stderr):
        return prepare_dataset(project, prepare, script, parameters)
