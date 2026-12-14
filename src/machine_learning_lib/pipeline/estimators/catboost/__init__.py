"""CatBoost with native categorical columns and a binary CBM codec."""

from pathlib import Path
from tempfile import TemporaryDirectory

from machine_learning_lib import register

from .._boosting import BoostingEstimator


@register.estimator("catboost", dependency="catboost")
class CatBoost(BoostingEstimator):
    importance_method = "prediction_values_change"
    importance_scale = "percent"

    def _pool(self, X, batch=None):
        from catboost import Pool

        return Pool(
            self._layout.encode(X),
            cat_features=list(self._layout.categorical),
            label=None if batch is None else self._layout.target(batch),
            weight=None if batch is None or batch.sample_weight is None
            else batch.sample_weight.to_numpy(dtype=float),
            thread_count=1,
        )

    def _estimator(self):
        from catboost import CatBoostClassifier, CatBoostRegressor

        return CatBoostRegressor if self._layout.problem == "regression" else CatBoostClassifier

    def _train(self, train, context):
        model = self._estimator()(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            random_seed=context.seed,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        stopping = context.stopping
        model.fit(
            self._pool(train.X, train),
            eval_set=None if stopping is None else self._pool(stopping.X, stopping),
            use_best_model=stopping is not None,
            early_stopping_rounds=None if stopping is None else context.patience,
        )
        history = model.get_evals_result()
        return model, {
            "train" if split == "learn" else "stopping": scores
            for split, scores in history.items()
        }

    def _predict(self, X):
        pool = self._pool(X)
        if self._layout.problem == "regression":
            return self._model.predict(pool, thread_count=1)
        matrix = self._model.predict_proba(pool, thread_count=1)
        return matrix[:, 1] if self._layout.problem == "binary" else matrix

    def _importance(self):
        return self._model.get_feature_importance(thread_count=1)

    def _serialize(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.cbm"
            self._model.save_model(str(path))
            return path.read_bytes()

    def _deserialize(self, data):
        return self._estimator()().load_model(blob=data)
