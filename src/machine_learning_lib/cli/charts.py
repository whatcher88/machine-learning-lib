"""Map chart arguments and write portable local exports."""

from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from .. import api, charts
from ..results._artifacts import export_destination


def arguments(parser):
    parser.add_argument("run_id", nargs="?", metavar="RUN_ID")
    parser.add_argument(
        "name", nargs="?", help="Preset name or 'table'. Omit for the run default"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Discover available charts without rendering",
    )
    parser.add_argument(
        "--data", type=Path, help="Local CSV or Parquet file in place of a run"
    )
    parser.add_argument("--table", help="Saved table for a custom chart")
    parser.add_argument("--kind", help="line, bar, scatter, histogram or box")
    parser.add_argument("--x")
    parser.add_argument("--y", action="append", help="Repeat for multiple measures")
    parser.add_argument("--metric", help="Choose a saved score for a named chart")
    parser.add_argument("--point", help="Saved point ID for folds or fit diagnostics")
    parser.add_argument("--dimension", help="Segment dimension")
    for option in ("color", "facet-col", "facet-row", "title", "subtitle", "caption"):
        parser.add_argument(f"--{option}")
    parser.add_argument(
        "--format", help="Request just html or png. By default export both"
    )


def _file_chart(path, kind, options):
    if not kind or not options.get("x"):
        raise ValueError("Local charts require --kind and --x")
    if not path.is_file():
        raise ValueError(f"Expected a local file: {path}")
    fields = [
        options[key]
        for key in ("x", "color", "facet_col", "facet_row")
        if key in options
    ]
    fields = list(dict.fromkeys([*fields, *options.get("y", [])]))
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, usecols=fields)
    elif path.suffix.lower() in (".parquet", ".pq"):
        frame = pd.read_parquet(path, columns=fields)
    else:
        raise ValueError("--data expects CSV or Parquet")
    result = charts.create_chart(frame, kind, **options)
    result.metadata["chart"] = kind
    return result


def _export(result, root, output):
    payloads = {}
    if output != "html":
        try:
            payloads["png"] = result.to_png()
        except charts.ImageUnavailable as exc:
            if output == "png":
                raise
            result.warnings.append(str(exc))
    if output != "png":
        payloads["html"] = result.to_html().encode("utf-8")
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=result.metadata["chart"] + "-", dir=root.resolve()))
    files = {}
    for suffix, payload in payloads.items():
        target = directory / f"chart.{suffix}"
        with export_destination(target) as stream:
            stream.write(payload)
        files[suffix] = str(target)
    return {**result.metadata, "files": files, "warnings": result.warnings}


def execute(kwargs):
    run_id = kwargs.pop("run_id")
    name = kwargs.pop("name")
    project = kwargs.pop("project")
    listing = kwargs.pop("list")
    data = kwargs.pop("data")
    output = kwargs.pop("format")
    options = {k: v for k, v in kwargs.items() if v is not None}
    if output not in (None, "png", "html"):
        raise ValueError("--format accepts png or html")
    if listing:
        if not run_id or name or data or options or output:
            raise ValueError("Use ml chart RUN_ID --list without rendering arguments")
        return api.list_charts(run_id, project=project)
    if data:
        if (
            run_id
            or project
            or {"table", "point", "metric", "dimension"} & options.keys()
        ):
            raise ValueError(
                "Use --data without a run, project or preset. Choose measures with --y"
            )
        result = _file_chart(data, options.pop("kind", None), options)
        root = Path.cwd() / "exports" / "charts"
    else:
        if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError("Specify a valid RUN_ID or use --data FILE")
        if name != "table" and {"x", "y", "kind", "table"} & options.keys():
            raise ValueError(
                "Use ml chart RUN_ID table --table NAME for custom mappings"
            )
        if name == "table" and "metric" in options:
            raise ValueError("Choose table measures with --y")
        handle = api.project(project)
        result = api.chart(run_id, name, project=handle, **options)
        root = handle.root / "exports" / run_id / "charts"
    return _export(result, root, output)
