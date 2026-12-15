"""Exact built-in estimator paths recorded before classifier/regressor separation."""

_ROOT = "machine_learning_lib.pipeline.estimators"
_ORIGINAL = {
    "catboost": ("catboost", "CatBoost"),
    "lightgbm": ("lightgbm", "LightGBM"),
    "xgboost": ("xgboost", "XGBoost"),
    "random_forest": ("sklearn.random_forest", "RandomForest"),
}


def estimator_path(name: str, problem: str, recorded: str) -> str:
    """Translate only the original class for the matching family and supported problem."""
    if name not in _ORIGINAL or problem not in {"binary", "multiclass", "regression"}:
        return recorded
    module, original = _ORIGINAL[name]
    if recorded != f"{_ROOT}.{module}.{original}":
        return recorded
    role = "regressor" if problem == "regression" else "classifier"
    separator = "_" if name == "random_forest" else "."
    return f"{_ROOT}.{module}{separator}{role}.{original}{role.title()}"
