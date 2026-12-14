"""One binary fit, independent of scoring and storage."""

from ..pipeline import BinaryPipeline
from ..types import Batch, Diagnostics, FeatureSchema, FitContext, Pipeline, TrainerSpec


class Trainer:
    def __init__(
        self, spec: TrainerSpec, *, positive_class: int | str = 1,
        diagnostics: frozenset[str] = frozenset(),
    ):
        self.spec = spec
        self.positive_class = positive_class
        self.diagnostics = diagnostics

    def fit(
        self, pipeline: Pipeline, train: Batch, *,
        calibration: Batch | None = None, correction: Batch | None = None,
    ) -> Diagnostics:
        if not isinstance(pipeline, BinaryPipeline):
            raise TypeError("Expected a trainable binary pipeline from build_pipeline")
        if calibration is not None or correction is not None:
            raise ValueError("This pipeline has no calibration or learned correction stage")
        if train.y is None or train.y.isna().any():
            raise ValueError("Expected a target for every training row")
        labels = train.y.unique().tolist()
        if len(labels) != 2 or self.positive_class not in labels:
            raise ValueError("Expected two training classes including the positive class")

        # The first recipe has an identity feature transform. Freeze its input order.
        names = tuple(train.X.columns)
        schema = FeatureSchema(
            names=names,
            logical_types=train.X.dtypes.astype(str).to_dict(),
            generated_names=names,
            source_columns={name: name for name in names},
        )
        context = FitContext(
            seed=self.spec.seed, schema=schema, problem="binary",
            class_mapping={label: i for i, label in enumerate(sorted(labels))},
            positive_class=self.positive_class, diagnostics=self.diagnostics,
        )
        pipeline.fit(Batch(train.X, train.y, train.sample_weight), context=context)
        diagnostics = {}
        for name in self.diagnostics:
            if name not in {"feature_importance", "training_history"}:
                continue
            if not getattr(pipeline.estimator.capabilities, name):
                diagnostics[name] = {"status": "unavailable", "reason": "Unsupported by estimator"}
                continue
            try:
                diagnostics[name] = getattr(pipeline.estimator, name)()
            except Exception as exc:
                diagnostics[name] = {"status": "warning", "reason": str(exc)}
        return diagnostics
