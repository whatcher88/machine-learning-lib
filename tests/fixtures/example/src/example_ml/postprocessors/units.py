from pandas import DataFrame

from machine_learning_lib import Postprocessor, Predictions, register


@register.postprocessor("expected_units")
class ExpectedUnits(Postprocessor):
    requires = {"probability"}
    produces = {"value"}

    def __init__(self, units_per_sale: float = 2.0):
        self.units_per_sale = units_per_sale

    def transform(self, predictions: Predictions, context: DataFrame | None) -> Predictions:
        units = predictions.probability * self.units_per_sale
        return Predictions(predictions.fields.assign(value=units))
