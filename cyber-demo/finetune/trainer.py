"""Shared training helpers for head-only fine-tuning.

Only the classification head is trainable; every frozen branch stays in eval
mode so BatchNorm running statistics do not drift while the head adapts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import nn


@dataclass
class TrainConfig:
    """Hyper-parameters shared by every torch fine-tuner.

    Attributes:
        epochs: Maximum number of passes over the new-user windows.
        lr: AdamW learning rate for the head.
        weight_decay: AdamW weight decay.
        batch_size: Mini-batch size.
        val_ratio: Stratified validation share; 0 disables validation.
        label_smoothing: Cross-entropy label smoothing.
        class_weight: ``"sqrt"``, ``"balanced"`` or ``"none"``.
        patience: Early-stopping patience in epochs.
        grad_clip: Gradient-norm clip; 0 disables clipping.
        seed: Seed for the split and the training loop.
        device: ``"cpu"``, ``"cuda"`` or ``"auto"``.
        unfreeze_end: Also unfreeze each model's optional end block.
    """

    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    val_ratio: float = 0.2
    label_smoothing: float = 0.05
    class_weight: str = "sqrt"
    patience: int = 5
    grad_clip: float = 5.0
    seed: int = 42
    device: str = "cpu"
    unfreeze_end: bool = False

    def validate(self) -> None:
        """Check the values before a run starts.

        Raises:
            ValueError: If any field is outside its allowed range.

        Example:
            TrainConfig().validate()
        """
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.lr <= 0:
            raise ValueError("lr must be > 0")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not 0.0 <= self.val_ratio < 1.0:
            raise ValueError("val_ratio must be in [0, 1)")
        if self.class_weight not in ("sqrt", "balanced", "none"):
            raise ValueError("class_weight must be sqrt, balanced or none")
        if self.patience < 1:
            raise ValueError("patience must be >= 1")


def movement_to_index(class_ids: list[int]) -> dict[int, int]:
    """Map MovementId values to model output indices.

    Parameters:
        class_ids: MovementId for each model output, in output order.

    Returns:
        ``{MovementId: output_index}``.

    Example:
        movement_to_index([1, 2, 3])            # {1: 0, 2: 1, 3: 2}
    """
    return {int(mid): index for index, mid in enumerate(class_ids)}


def stratified_split(
    labels: np.ndarray, val_ratio: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split rows per class so every class keeps at least one training row.

    Classes with a single row stay in training; classes with two or more rows
    contribute at least one validation row when ``val_ratio > 0``.

    Parameters:
        labels: Integer labels ``(N,)``.
        val_ratio: Target validation share.
        seed: Shuffle seed.

    Returns:
        ``(train_indices, val_indices)`` sorted ascending.

    Example:
        tr, va = stratified_split(np.array([1, 1, 2, 2]), 0.5, 42)
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train: list[int] = []
    val: list[int] = []
    for cls in np.unique(labels):
        rows = np.flatnonzero(labels == cls)
        rng.shuffle(rows)
        if val_ratio <= 0 or len(rows) < 2:
            train.extend(rows.tolist())
            continue
        n_val = int(round(len(rows) * val_ratio))
        n_val = min(max(n_val, 1), len(rows) - 1)
        val.extend(rows[:n_val].tolist())
        train.extend(rows[n_val:].tolist())
    return np.sort(np.asarray(train, int)), np.sort(np.asarray(val, int))


def class_weight_tensor(labels: np.ndarray, n_classes: int, mode: str) -> torch.Tensor:
    """Build a cross-entropy class-weight vector.

    Parameters:
        labels: Training labels ``(N,)``.
        n_classes: Number of model outputs.
        mode: ``"sqrt"`` (square-root inverse frequency, clipped to 0.5-4),
            ``"balanced"`` (inverse frequency) or ``"none"``.

    Returns:
        Float tensor ``(n_classes,)``.

    Example:
        weights = class_weight_tensor(np.array([0, 0, 1]), 2, "sqrt")
    """
    counts = np.bincount(np.asarray(labels, int), minlength=n_classes).astype(np.float64)
    weights = np.ones(n_classes, dtype=np.float64)
    if mode == "none":
        return torch.tensor(weights, dtype=torch.float32)
    present = counts > 0
    if not present.any():
        return torch.tensor(weights, dtype=torch.float32)
    if mode == "balanced":
        weights[present] = counts.sum() / (present.sum() * counts[present])
    elif mode == "sqrt":
        weights[present] = np.sqrt(counts.sum() / (present.sum() * counts[present]))
    else:
        raise ValueError(f"unsupported class_weight mode: {mode}")
    if mode == "sqrt":
        weights = np.clip(weights, 0.5, 4.0)
    weights[present] = weights[present] / weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> dict[str, Any]:
    """Compute accuracy, macro-F1 and per-class recall.

    Macro-F1 averages only over classes present in ``y_true`` so a class that
    was not recorded by the new user does not force a zero score.

    Parameters:
        y_true: Integer ground truth ``(N,)``.
        y_pred: Integer predictions ``(N,)``.
        n_classes: Number of model outputs.

    Returns:
        ``{"accuracy", "macro_f1", "per_class_recall", "support"}``.

    Example:
        m = classification_metrics(np.array([0, 1]), np.array([0, 1]), 2)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    accuracy = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    f1_scores: list[float] = []
    recalls: dict[int, float] = {}
    support: dict[int, int] = {}
    for cls in range(n_classes):
        tp = int(((y_pred == cls) & (y_true == cls)).sum())
        fp = int(((y_pred == cls) & (y_true != cls)).sum())
        fn = int(((y_pred != cls) & (y_true == cls)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        support[cls] = tp + fn
        if tp + fn:
            f1_scores.append(f1)
            recalls[cls] = recall
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_recall": recalls,
        "support": support,
    }


def tensorize(inputs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Convert numpy arrays in an input dict to tensors.

    ``labels`` becomes ``long``; every other array becomes ``float32``.

    Parameters:
        inputs: ``{"seq": ndarray, "glob": ndarray, "labels": ndarray, ...}``.

    Returns:
        The same keys with tensors.

    Example:
        data = tensorize({"seq": np.zeros((4, 6, 400)),
                          "labels": np.array([0, 1, 0, 1])})
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in inputs.items():
        if isinstance(value, np.ndarray):
            dtype = torch.long if key == "labels" else torch.float32
            out[key] = torch.as_tensor(value, dtype=dtype)
        elif torch.is_tensor(value):
            out[key] = value
        else:
            raise TypeError(f"input {key!r} must be a numpy array or tensor")
    return out


def select_rows(
    data: Mapping[str, torch.Tensor], indices: np.ndarray, device: torch.device
) -> dict[str, torch.Tensor]:
    """Index every tensor in a batch dict and move it to ``device``.

    Parameters:
        data: Tensor dict.
        indices: Row indices to keep.
        device: Destination device.

    Returns:
        The selected tensors.

    Example:
        batch = select_rows(data, np.array([0, 2]), torch.device("cpu"))
    """
    index = torch.as_tensor(indices, dtype=torch.long, device=device)
    return {key: value[index].to(device) for key, value in data.items()}


def freeze_all_except(model: nn.Module, prefixes: tuple[str, ...]) -> None:
    """Freeze every parameter whose name is not under one of ``prefixes``.

    Parameters:
        model: The network to modify.
        prefixes: Parameter-name prefixes to keep trainable, e.g. ``("head",)``.

    Returns:
        None. ``requires_grad`` is updated in place.

    Example:
        freeze_all_except(model, ("head",))
    """
    for name, parameter in model.named_parameters():
        keep = any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)
        parameter.requires_grad_(keep)


def set_trainable_mode(model: nn.Module, modules: list[nn.Module]) -> None:
    """Put the whole model in eval mode, then the trainable heads in train mode.

    This keeps frozen BatchNorm statistics fixed while head dropout stays
    active.

    Parameters:
        model: The network.
        modules: Modules that must be in training mode.

    Example:
        set_trainable_mode(model, [model.head])
    """
    model.eval()
    for module in modules:
        module.train()


def _evaluate(
    model: nn.Module,
    forward: Callable[[nn.Module, Mapping[str, torch.Tensor]], torch.Tensor],
    data: Mapping[str, torch.Tensor],
    n_classes: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run one forward pass and compute metrics.

    Parameters:
        model: The network.
        forward: Callable returning logits for a batch dict.
        data: Batch dict on the target device.
        n_classes: Number of outputs.

    Returns:
        ``(metrics, predictions)``.

    Example:
        metrics, pred = _evaluate(model, forward, val_data, 10)
    """
    model.eval()
    with torch.no_grad():
        logits = forward(model, data)
        predictions = logits.argmax(dim=1).cpu().numpy()
    labels = data["labels"].detach().cpu().numpy()
    return classification_metrics(labels, predictions, n_classes), predictions


def evaluate_model(
    model: nn.Module,
    forward: Callable[[nn.Module, Mapping[str, torch.Tensor]], torch.Tensor],
    data: Mapping[str, torch.Tensor],
    n_classes: int,
) -> dict[str, Any]:
    """Evaluate one model on a tensor dict without training.

    Parameters:
        model: The network.
        forward: Callable returning logits for a batch dict.
        data: Tensor dict on CPU or any device.
        n_classes: Number of outputs.

    Returns:
        Accuracy, macro-F1 and per-class recall.

    Example:
        metrics = evaluate_model(model, forward, data, 10)
    """
    device = next(model.parameters()).device
    moved = {key: value.to(device) for key, value in data.items()}
    metrics, _ = _evaluate(model, forward, moved, n_classes)
    return metrics


def fit_torch(
    model: nn.Module,
    forward: Callable[[nn.Module, Mapping[str, torch.Tensor]], torch.Tensor],
    data: Mapping[str, torch.Tensor],
    config: TrainConfig,
    n_classes: int,
    trainable_modules: list[nn.Module],
    control_data: Mapping[str, torch.Tensor] | None = None,
    control_baseline: dict[str, Any] | None = None,
    control_max_drop: float = 0.02,
) -> dict[str, Any]:
    """Train a classification head with early stopping on validation macro-F1.

    When ``control_data`` is given, every epoch is also scored on the original
    user's control set.  An epoch is accepted only if its control macro-F1 stays
    within ``control_max_drop`` of ``control_baseline``; otherwise the state is
    rejected.  If every epoch is rejected, the original state is returned with
    ``not_updated=True``.

    Parameters:
        model: Network with ``requires_grad`` already restricted to the head.
        forward: ``forward(model, batch) -> logits``.
        data: Tensor dict containing at least ``labels`` and the model inputs.
        config: Training hyper-parameters.
        n_classes: Number of model outputs.
        trainable_modules: Modules to keep in training mode.
        control_data: Optional original-user tensor dict for evaluation only.
        control_baseline: Metrics of the original model on ``control_data``.
        control_max_drop: Maximum allowed macro-F1 drop on the control set.

    Returns:
        ``{"best_state", "best_epoch", "metrics", "history", "split",
        "control", "not_updated"}``.

    Example:
        result = fit_torch(model, lambda m, b: m(b["seq"]), data, cfg, 10,
                           [model.head], control_data, baseline, 0.02)
    """
    config.validate()
    device_name = config.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model.to(device)
    initial_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    control_tensors = None
    if control_data is not None:
        control_tensors = {
            key: value.to(device) for key, value in control_data.items()
        }

    labels = data["labels"].detach().cpu().numpy()
    train_idx, val_idx = stratified_split(labels, config.val_ratio, config.seed)
    train_data = select_rows(data, train_idx, device)
    val_data = select_rows(data, val_idx, device) if len(val_idx) else None
    initial_metrics, _ = _evaluate(
        model, forward, val_data if val_data is not None else train_data, n_classes
    )

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("no trainable parameters; freeze_all_except kept nothing")
    optimizer = torch.optim.AdamW(
        parameters, lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs)
    )
    weights = class_weight_tensor(labels[train_idx], n_classes, config.class_weight).to(
        device
    )
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=config.label_smoothing
    )

    rng = torch.Generator(device="cpu").manual_seed(config.seed)
    n_train = len(train_idx)
    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_score = -1.0
    stale = 0
    rejected_epochs = 0

    for epoch in range(1, config.epochs + 1):
        set_trainable_mode(model, trainable_modules)
        order = torch.randperm(n_train, generator=rng).to(device)
        loss_sum = 0.0
        for start in range(0, n_train, config.batch_size):
            index = order[start : start + config.batch_size]
            batch = {key: value[index] for key, value in train_data.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = forward(model, batch)
            loss = criterion(logits, batch["labels"])
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip)
            optimizer.step()
            loss_sum += float(loss.item()) * len(index)
        scheduler.step()

        if val_data is None:
            metrics, _ = _evaluate(model, forward, train_data, n_classes)
        else:
            metrics, _ = _evaluate(model, forward, val_data, n_classes)
        control_metrics = None
        control_allowed = True
        if control_tensors is not None:
            control_metrics, _ = _evaluate(model, forward, control_tensors, n_classes)
            if control_baseline is not None:
                control_allowed = (
                    control_metrics["macro_f1"]
                    >= control_baseline["macro_f1"] - control_max_drop
                )
        if not control_allowed:
            rejected_epochs += 1
        score = metrics["macro_f1"]
        improved = control_allowed and (
            val_data is None or score > best_score + 1e-4
        )
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale = 0
        elif val_data is not None:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / max(n_train, 1),
                "score": best_score,
                **{f"{'val' if val_data is not None else 'train'}_{k}": v
                   for k, v in metrics.items()
                   if k not in ("per_class_recall", "support")},
                "control_macro_f1": (
                    None if control_metrics is None else control_metrics["macro_f1"]
                ),
                "control_allowed": control_allowed,
            }
        )
        if val_data is not None and stale >= config.patience:
            break

    not_updated = best_state is None
    if best_state is None:
        best_state = initial_state
    model.load_state_dict(best_state)
    final_metrics, _ = _evaluate(
        model, forward, val_data if val_data is not None else train_data, n_classes
    )
    control_after = None
    if control_tensors is not None:
        control_after, _ = _evaluate(model, forward, control_tensors, n_classes)
    control_summary = None
    if control_after is not None:
        before = control_baseline or {}
        delta = {
            key: float(control_after[key] - before[key])
            for key in ("accuracy", "macro_f1")
            if key in before
        }
        constraint_ok = True
        if before:
            constraint_ok = (
                control_after["macro_f1"]
                >= before["macro_f1"] - control_max_drop
            )
        control_summary = {
            "before": before,
            "after": control_after,
            "delta": delta,
            "max_drop": float(control_max_drop),
            "constraint_ok": bool(constraint_ok),
            "rejected_epochs": int(rejected_epochs),
        }
    return {
        "best_state": best_state,
        "best_epoch": best_epoch,
        "metrics": final_metrics,
        "new_user_before": initial_metrics,
        "history": history,
        "split": {"train": train_idx, "val": val_idx},
        "control": control_summary,
        "not_updated": bool(not_updated),
    }
