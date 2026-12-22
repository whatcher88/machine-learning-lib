"""Keep optional provider calls outside the local result transaction."""

from ..tracking import WandbTracker, publish


def tracker_for(project, tracker=None):
    if tracker is not None:
        return tracker
    config = project.marker.tracking
    if config:
        return WandbTracker(entity=config.entity, project=config.project)
    return None


def publish_saved(project, store, tracker, run_id, *, finding_id=None):
    receipt = publish(store, tracker, run_id, finding_id=finding_id)
    config = project.marker.tracking
    if config and config.required and receipt["status"] != "confirmed":
        raise RuntimeError(
            f"Run {run_id} was saved locally. Required tracking is {receipt['status']}. "
            "Retry publication by run ID."
        )
    return receipt
