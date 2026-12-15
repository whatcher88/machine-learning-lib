"""LightGBM's native categorical splits, weighted validation and text codec."""

from abc import abstractmethod

from .._boosting import BoostingEstimator


class LightGBMEstimator(BoostingEstimator):
    importance_method = "gain"
    importance_scale = "native"

    @abstractmethod
    def _objective(self) -> dict[str, str | int]:
        """Return the native loss and its required parameters."""

    def _dataset(self, batch, reference=None):
        import lightgbm as lgb

        return lgb.Dataset(
            self._matrix(batch.X),
            label=self._layout.target(batch),
            weight=None if batch.sample_weight is None else batch.sample_weight.to_numpy(),
            categorical_feature=[
                i for i, name in enumerate(batch.X) if name in self._layout.categorical
            ],
            reference=reference,
        )

    def _train(self, train, context):
        import lightgbm as lgb

        params = {
            **self._objective(),
            "learning_rate": self.learning_rate,
            "max_depth": self.depth,
            "num_leaves": min(31, 2**self.depth),
            "seed": context.seed,
            "num_threads": 1,
            "verbosity": -1,
            "force_col_wise": True,
        }
        if self.eval_metric is not None:
            params["metric"] = self._native_eval_metric
        history = {}
        training = self._dataset(train)
        datasets = {"train": training}
        callbacks = [lgb.record_evaluation(history)]
        if context.stopping is not None:
            datasets["stopping"] = self._dataset(context.stopping, reference=training)
            callbacks.append(lgb.early_stopping(context.patience, verbose=False))
        model = lgb.train(
            params,
            training,
            num_boost_round=self.iterations,
            valid_sets=list(datasets.values()),
            valid_names=list(datasets),
            callbacks=callbacks,
        )
        if context.stopping is not None:
            self.best_iteration = model.best_iteration
        return model, history

    def _predict(self, X):
        return self._model.predict(self._matrix(X), num_threads=1)

    def _importance(self):
        return self._model.feature_importance(importance_type="gain")

    def _serialize(self):
        return self._model.model_to_string().encode()

    def _deserialize(self, data):
        import lightgbm as lgb

        return lgb.Booster(model_str=data.decode())
