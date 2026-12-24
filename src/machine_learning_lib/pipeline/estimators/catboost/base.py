"""CatBoost with native categorical columns and a binary CBM codec."""

from abc import abstractmethod
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .._boosting import BoostingEstimator


class CatBoostEstimator(BoostingEstimator):
    importance_method = "prediction_values_change"
    importance_scale = "percent"

    def _pool(self, X, batch=None):
        from catboost import Pool

        weights = None
        if batch is not None:
            if batch.sample_weight is not None:
                weights = batch.sample_weight.to_numpy(dtype=float)
            elif self.eval_metric == "auc":
                # Weighted AUC needs explicit training weights even when only validation
                # rows carry weights. Unit weights preserve an unweighted split.
                weights = np.ones(len(X))
        return Pool(
            self._layout.encode(X),
            cat_features=list(self._layout.categorical),
            label=None if batch is None else self._target(batch),
            weight=weights,
            thread_count=1,
        )

    def _target(self, batch):
        return self._layout.target(batch)

    @abstractmethod
    def _new_model(self, **params):
        """Create the native model for both fitting and CBM loading."""

    def _train(self, train, context):
        model = self._new_model(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            eval_metric=self._native_eval_metric,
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
        if context.stopping is not None:
            self.best_iteration = model.get_best_iteration() + 1
        return model, {
            "train" if split == "learn" else "stopping": scores for split, scores in history.items()
        }

    def _importance(self):
        return self._model.get_feature_importance(thread_count=1)

    def _serialize(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.cbm"
            self._model.save_model(str(path))
            return path.read_bytes()

    def _deserialize(self, data):
        return self._new_model().load_model(blob=data)
