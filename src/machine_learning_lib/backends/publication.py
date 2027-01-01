"""Keep optional provider calls outside the local result transaction."""

from ..tracking import WandbTracker, publish, publish_experiment


def tracker_for(project, tracker=None):
    if tracker is not None:
        return tracker
    config = project.marker.tracking
    if config:
        return WandbTracker(entity=config.entity, project=config.project)
    return None


def publish_saved(project, store, tracker, run_id=None, *, finding_id=None, experiment_id=None):
    if experiment_id is not None:
        receipt = publish_experiment(store, tracker, experiment_id)
        name = f"Experiment {experiment_id}"
    else:
        receipt = publish(store, tracker, run_id, finding_id=finding_id)
        name = f"Run {run_id}"
        if finding_id is None:
            # The reports by segment of a run are sent with it.
            reports = [
                publish(store, tracker, run_id, definition=definition)
                for _, definition in store.segment_reports(run_id)
            ]
            if reports:
                receipt = {**receipt, "segments": reports}
    config = project.marker.tracking
    if config and config.required and receipt["status"] != "confirmed":
        raise RuntimeError(
            f"{name} was saved locally. Required tracking is {receipt['status']}. "
            "Retry publication by ID."
        )
    return receipt
