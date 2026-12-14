"""Imported only for a neural fit. No optimization state is needed for prediction."""

from copy import deepcopy


def _criterion(adapter, context):
    from torch.nn import functional as F

    if context.problem == "binary" and adapter.output == "probability":
        name, function = "bce", F.binary_cross_entropy
    else:
        if context.problem != "regression" and adapter.output != "logits":
            raise ValueError("Expected logits for this classification network")
        name, function = {
            "binary": ("bce_with_logits", F.binary_cross_entropy_with_logits),
            "multiclass": ("cross_entropy", F.cross_entropy),
            "regression": ("mse", F.mse_loss),
        }[context.problem]
    if context.loss is not None and context.loss != name:
        raise ValueError(f"Expected loss {name!r} for this network output")
    return name, function


def _data(adapter, batch):
    import torch

    arrays = adapter._inputs(batch.X)
    dtype = torch.long if adapter._layout.problem == "multiclass" else torch.float32
    target = torch.tensor(adapter._layout.target(batch), dtype=dtype)
    weights = torch.ones(len(target))
    if batch.sample_weight is not None:
        weights = torch.tensor(batch.sample_weight.to_numpy(dtype=float), dtype=torch.float32)
        if not weights.isfinite().all() or (weights < 0).any() or not weights.sum():
            raise ValueError("Expected finite nonnegative sample weights with positive sum")
    return arrays, target, weights


def train(adapter, model, batch, context):
    import torch

    name, criterion = _criterion(adapter, context)
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    if context.optimizer not in optimizers:
        raise ValueError(f"Unknown optimizer {context.optimizer!r}")
    optimizer = optimizers[context.optimizer](model.parameters(), lr=context.learning_rate)
    training = _data(adapter, batch)
    stopping = None if context.stopping is None else _data(adapter, context.stopping)

    def epoch(data, *, fit):
        arrays, target, weights = data
        model.train(fit)
        n = len(target)
        order = torch.randperm(n) if fit and context.shuffle else torch.arange(n)
        total = 0.0
        with torch.set_grad_enabled(fit):
            for idx in order.split(context.batch_size):
                w = weights[idx].to(context.device)
                if not w.sum():
                    continue
                inputs = [values[idx].to(context.device) for values in arrays]
                output = adapter._forward(model, inputs)
                losses = criterion(output, target[idx].to(context.device), reduction="none")
                weighted = (losses * w).sum()
                if not weighted.isfinite():
                    raise ValueError("Nonfinite network loss")
                total += weighted.item()
                if fit:
                    optimizer.zero_grad(set_to_none=True)
                    (weighted / w.sum()).backward()
                    optimizer.step()
        return total / weights.sum().item()

    history = []
    best = None
    best_loss = float("inf")
    for step in range(1, context.max_epochs + 1):
        history.append((step, "train", name, epoch(training, fit=True)))
        if stopping is not None:
            loss = epoch(stopping, fit=False)
            history.append((step, "stopping", name, loss))
            if loss < best_loss:
                best_loss = loss
                best_step = step
                best = deepcopy(model.state_dict())
            elif step - best_step >= context.patience:
                break
    if best is not None:
        model.load_state_dict(best)
        adapter.best_iteration = best_step
    return history
