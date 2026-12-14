"""Select a frozen model and optional saved scoring plan."""

from ..config._schema import SegmentReport
from ..config._yaml import Document, read_yaml
from .locations import resolve_archive, result_store


def _source(project, source, read_object):
    if source is None:
        return None
    if (
        isinstance(source, str)
        and "/" not in source
        and not source.endswith((".gz", ".tar"))
        and not (project.root / source).exists()
    ):
        source = f"duckdb://results/{source}/model"
    return resolve_archive(source, project, read_object=read_object)


def _evaluation_inputs(
    project, model, task, profile, source, source_run_id, segments_file, read_object
):
    if segments_file is not None and source_run_id is None:
        if not isinstance(source, str) or "/" in source:
            raise ValueError("A segments file requires a source run ID")
        source_run_id, source = source, None
    if source_run_id is None:
        return {"source": _source(project, source, read_object)}
    if task != "evaluate" or source is not None:
        raise ValueError("Use source_run_id only for evaluate and without a separate source")
    store = result_store(project)
    previous = store.get_run(source_run_id)
    if previous.status != "completed" or previous.model_uri is None or previous.template != model:
        raise ValueError("Select a completed training run of the same template")
    if profile and profile != previous.profile:
        raise ValueError("Reporting uses the source run's profile")
    segments = None
    if segments_file is not None:
        path = project.root / segments_file
        raw, _ = read_yaml(path)
        if set(raw) == {"evaluation"}:
            raw = raw["evaluation"]
        segments = Document(path, raw).validate(SegmentReport).segments
    scoring = {}
    if "operating_points" in previous.artifacts:
        points = previous.table("operating_points")
        if len(points) != 1 or points.at[0, "metric"] != "recall_at_1pct_fpr":
            raise ValueError("Expected the original global binary operating point")
        scoring["threshold"] = points.at[0, "threshold"]
    return {
        "source": resolve_archive(previous.model_uri, project),
        "replay": {
            "run_id": previous.run_id,
            "plan": store.get_plan(previous.run_id),
            "metrics": previous.metrics,
            "segments": segments,
            "scoring": scoring,
        },
    }
