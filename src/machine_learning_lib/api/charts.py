"""Read-only application entry points for run charts."""

from ..charts.base import ChartResult
from ..charts.catalog import Evidence
from ..charts.runs import render
from .locations import result_store
from .projects import _project


def list_charts(run_id, *, project=None) -> dict:
    """List available charts and source fields without loading a plotting backend."""
    return Evidence(result_store(_project(project)), run_id).listing()


def chart(run_id, name=None, *, project=None, **options) -> ChartResult:
    """Render a named chart or map a saved table from one completed run."""
    return render(Evidence(result_store(_project(project)), run_id), name, **options)
