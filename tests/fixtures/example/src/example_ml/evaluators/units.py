from machine_learning_lib import Batch, Evaluator, Predictions, Report, register


@register.evaluator("unit_errors")
class UnitErrors(Evaluator):
    requires = {"value", "context.units"}
    produces = {"units_mae": "min"}

    def evaluate(self, batch: Batch, predictions: Predictions) -> Report:
        predictions.check_keys(batch)
        if batch.context is None:
            raise ValueError("Missing evaluation context")
        errors = (batch.context["units"] - predictions.value).abs()
        return Report(
            scalars={"units_mae": float(errors.mean(skipna=False))},
            counts={"rows": len(errors)},
        )
