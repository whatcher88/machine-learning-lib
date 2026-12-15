"""XGBoost with explicit categorical slots and UBJSON model state."""

from abc import abstractmethod

from .._boosting import BoostingEstimator


class XGBoostEstimator(BoostingEstimator):
    importance_method = "gain"
    importance_scale = "native"

    @abstractmethod
    def _objective(self) -> dict[str, str | int]:
        """Return the native loss and its required parameters."""

    def _dmatrix(self, X, batch=None):
        import xgboost as xgb

        return xgb.DMatrix(
            self._matrix(X),
            label=None if batch is None else self._layout.target(batch),
            weight=None
            if batch is None or batch.sample_weight is None
            else batch.sample_weight.to_numpy(),
            feature_types=["c" if k in self._layout.categorical else "q" for k in X],
            enable_categorical=True,
            nthread=1,
        )

    def _train(self, train, context):
        import xgboost as xgb

        params = {
            **self._objective(),
            "learning_rate": self.learning_rate,
            "max_depth": self.depth,
            "seed": context.seed,
            "nthread": 1,
            "tree_method": "hist",
        }
        if self.eval_metric is not None:
            params["eval_metric"] = self._native_eval_metric
        history = {}
        training = self._dmatrix(train.X, train)
        datasets = [(training, "train")]
        callbacks = []
        if context.stopping is not None:
            datasets.append((self._dmatrix(context.stopping.X, context.stopping), "stopping"))
            callbacks.append(xgb.callback.EarlyStopping(rounds=context.patience, save_best=True))
        model = xgb.train(
            params,
            training,
            num_boost_round=self.iterations,
            evals=datasets,
            evals_result=history,
            callbacks=callbacks,
            verbose_eval=False,
        )
        if context.stopping is not None:
            self.best_iteration = model.best_iteration + 1
        return model, history

    def _predict(self, X):
        return self._model.predict(self._dmatrix(X))

    def _importance(self):
        # XGBoost omits unused columns from get_score even though they are in this fit.
        gains = self._model.get_score(importance_type="gain")
        return [gains.get(f"f{i}", 0.0) for i in range(self._model.num_features())]

    def _serialize(self):
        return bytes(self._model.save_raw(raw_format="ubj"))

    def _deserialize(self, data):
        import xgboost as xgb

        # The native loader can spawn OpenMP workers before reading booster settings.
        with xgb.config_context(nthread=1):
            model = xgb.Booster()
            model.load_model(bytearray(data))
        model.set_param({"nthread": 1})
        return model
