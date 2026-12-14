"""Group fitted mappings by one prediction-time field without changing row order."""

from collections import Counter

import numpy as np
import pandas as pd


def group_rows(keys: pd.Index, fields: tuple[str, ...], context: pd.DataFrame | None):
    """Return each non-null group and its row positions, plus missing rows under None."""
    if not fields:
        if context is not None:
            raise ValueError("Global mapping requires no context")
        return {}
    if context is None or tuple(context) != fields or not context.index.equals(keys):
        raise ValueError(f"Expected aligned context fields: {fields}")
    values = context[fields[0]]
    # Categorical groupby indices can omit missing positions even with dropna=False.
    missing = np.flatnonzero(values.isna())
    result = {None: missing} if missing.size else {}
    groups = values.groupby(values, sort=False, observed=True, dropna=True).indices
    for key, rows in groups.items():
        if isinstance(key, np.generic):
            key = key.item()
        if (
            type(key) not in (str, int, float, bool)
            or (isinstance(key, float) and not np.isfinite(key))
        ):
            raise ValueError("Expected a string, boolean or finite numeric group")
        result[key] = rows
    if sum(map(len, result.values())) != len(keys):
        raise ValueError("Expected one routing group per row")
    return result


def routes(keys, fields, context, state, counts: Counter):
    """Choose one fitted mapping per row. Persist labels as values, not JSON keys."""
    groups = group_rows(keys, fields, context)
    if not fields:
        yield slice(None), state["global"]
        return
    fitted = {g["value"]: g for g in state["groups"]}
    for key, rows in groups.items():
        group = fitted.get(key)
        if group is not None and not group.get("fallback"):
            yield rows, group
        else:
            reason = "missing" if key is None else "unseen"
            if group is not None:
                reason = group["fallback"]
            counts[reason] += len(rows)
            yield rows, state["global"]
