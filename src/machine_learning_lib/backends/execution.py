"""One task and prediction archive path for local and cloud workers."""

from ..artifacts import ArchiveWriter
from ..pipeline import archive_metadata
from ..ranking import scoring_fingerprint
from ..tasks import LocalTaskContext, run_task


def execute_task(project, request, dataset, plan, *, predictor=None, frozen_scoring=None):
    evidence = []

    def observe(batch):
        evidence.append(scoring_fingerprint(plan, batch))

    result = run_task(
        LocalTaskContext(
            project,
            request,
            dataset,
            predictor=predictor,
            observe_test=observe if plan.get("ranking_reference") else None,
            frozen_scoring=frozen_scoring,
        )
    )
    return result, tuple(evidence)


def archive_model(model, request, wheel, lock):
    writer = ArchiveWriter()
    model.save(writer)
    return writer.finish(
        components_package=request.components_package,
        wheel=wheel,
        environment_lock=lock,
        **archive_metadata(model),
    )
