from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge


TaskKind = Literal["binary", "regression"]
DownstreamModel = Literal["mlp", "logreg", "rf", "ridge"]


@dataclass(frozen=True)
class Split:
    X_train: np.ndarray
    X_test: np.ndarray
    S_train: np.ndarray
    S_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


def make_split(
    X: np.ndarray,
    S: np.ndarray,
    y: np.ndarray,
    seed: int,
    test_size: float = 0.30,
    task: TaskKind = "binary",
) -> Split:
    stratify = y if task == "binary" else None
    X_train, X_test, S_train, S_test, y_train, y_test = train_test_split(
        X,
        S,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    return Split(
        X_train=X_train,
        X_test=X_test,
        S_train=S_train,
        S_test=S_test,
        y_train=y_train,
        y_test=y_test,
    )


def infer_task_from_y(y: np.ndarray) -> TaskKind:
    if np.issubdtype(y.dtype, np.floating):
        return "regression"
    return "binary"


@dataclass(frozen=True)
class UtilityMetrics:
    task: TaskKind
    model: str
    accuracy: float | None = None
    auc: float | None = None
    mse: float | None = None
    r2: float | None = None


@dataclass(frozen=True)
class LeakageMetrics:
    model: str
    accuracy: float
    balanced_accuracy: float
    auc: float | None


@dataclass(frozen=True)
class FairnessMetrics:
    dp_gap: float
    eo_gap: float
    acc_parity_gap: float


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    try:
        return float(roc_auc_score(y_true, scores))
    except Exception:
        return None


def _get_utility_predictions(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    model: DownstreamModel = "mlp",
) -> np.ndarray:
    """Train utility model and return predictions on test set."""
    task = infer_task_from_y(y_train)
    if task == "binary":
        if model == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(
                50,), max_iter=800, random_state=0)
            clf.fit(Z_train, y_train)
            return clf.predict(Z_test)
        if model == "logreg":
            clf = LogisticRegression(max_iter=2000, n_jobs=None)
            clf.fit(Z_train, y_train)
            return clf.predict(Z_test)
        if model == "rf":
            clf = RandomForestClassifier(n_estimators=200, random_state=0)
            clf.fit(Z_train, y_train)
            return clf.predict(Z_test)
        raise ValueError(
            f"Unsupported downstream model for binary utility: {model}")
    else:
        if model == "mlp":
            reg = MLPRegressor(hidden_layer_sizes=(
                50,), max_iter=800, random_state=0)
            reg.fit(Z_train, y_train)
            return reg.predict(Z_test)
        if model == "rf":
            reg = RandomForestRegressor(n_estimators=200, random_state=0)
            reg.fit(Z_train, y_train)
            return reg.predict(Z_test)
        if model == "ridge":
            reg = Ridge(alpha=1.0, random_state=0)
            reg.fit(Z_train, y_train)
            return reg.predict(Z_test)
        raise ValueError(
            f"Unsupported downstream model for regression utility: {model}")


def eval_utility(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_test: np.ndarray,
    y_test: np.ndarray,
    model: DownstreamModel = "mlp",
) -> UtilityMetrics:
    task = infer_task_from_y(y_train)
    if task == "binary":
        if model == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(
                50,), max_iter=800, random_state=0)
            clf.fit(Z_train, y_train)
            y_pred = clf.predict(Z_test)
            acc = float(accuracy_score(y_test, y_pred))
            auc = None
            if hasattr(clf, "predict_proba"):
                auc = _safe_auc(y_test, clf.predict_proba(Z_test)[:, 1])
            return UtilityMetrics(task=task, model=model, accuracy=acc, auc=auc)

        if model == "logreg":
            clf = LogisticRegression(max_iter=2000, n_jobs=None)
            clf.fit(Z_train, y_train)
            y_pred = clf.predict(Z_test)
            acc = float(accuracy_score(y_test, y_pred))
            auc = None
            if hasattr(clf, "predict_proba"):
                auc = _safe_auc(y_test, clf.predict_proba(Z_test)[:, 1])
            return UtilityMetrics(task=task, model=model, accuracy=acc, auc=auc)

        if model == "rf":
            clf = RandomForestClassifier(n_estimators=200, random_state=0)
            clf.fit(Z_train, y_train)
            y_pred = clf.predict(Z_test)
            acc = float(accuracy_score(y_test, y_pred))
            auc = None
            if hasattr(clf, "predict_proba"):
                auc = _safe_auc(y_test, clf.predict_proba(Z_test)[:, 1])
            return UtilityMetrics(task=task, model=model, accuracy=acc, auc=auc)

        raise ValueError(
            f"Unsupported downstream model for binary utility: {model}")
    else:
        if model == "mlp":
            reg = MLPRegressor(hidden_layer_sizes=(
                50,), max_iter=800, random_state=0)
            reg.fit(Z_train, y_train)
            y_pred = reg.predict(Z_test)
            mse = float(mean_squared_error(y_test, y_pred))
            r2 = float(r2_score(y_test, y_pred))
            return UtilityMetrics(task=task, model=model, mse=mse, r2=r2)

        if model == "rf":
            reg = RandomForestRegressor(n_estimators=200, random_state=0)
            reg.fit(Z_train, y_train)
            y_pred = reg.predict(Z_test)
            mse = float(mean_squared_error(y_test, y_pred))
            r2 = float(r2_score(y_test, y_pred))
            return UtilityMetrics(task=task, model=model, mse=mse, r2=r2)

        if model == "ridge":
            reg = Ridge(alpha=1.0, random_state=0)
            reg.fit(Z_train, y_train)
            y_pred = reg.predict(Z_test)
            mse = float(mean_squared_error(y_test, y_pred))
            r2 = float(r2_score(y_test, y_pred))
            return UtilityMetrics(task=task, model=model, mse=mse, r2=r2)

        raise ValueError(
            f"Unsupported downstream model for utility: {model}")


def eval_leakage(
    Z_train: np.ndarray,
    S_train: np.ndarray,
    Z_test: np.ndarray,
    S_test: np.ndarray,
    model: DownstreamModel = "mlp",
) -> LeakageMetrics:
    if model == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(
            50,), max_iter=800, random_state=0)
        clf.fit(Z_train, S_train)
        s_pred = clf.predict(Z_test)
        acc = float(accuracy_score(S_test, s_pred))
        bacc = float(balanced_accuracy_score(S_test, s_pred))
        auc = None
        if hasattr(clf, "predict_proba"):
            auc = _safe_auc(S_test, clf.predict_proba(Z_test)[:, 1])
        return LeakageMetrics(model=model, accuracy=acc, balanced_accuracy=bacc, auc=auc)

    if model == "logreg":
        clf = LogisticRegression(max_iter=2000, n_jobs=None)
        clf.fit(Z_train, S_train)
        s_pred = clf.predict(Z_test)
        acc = float(accuracy_score(S_test, s_pred))
        bacc = float(balanced_accuracy_score(S_test, s_pred))
        auc = None
        if hasattr(clf, "predict_proba"):
            auc = _safe_auc(S_test, clf.predict_proba(Z_test)[:, 1])
        return LeakageMetrics(model=model, accuracy=acc, balanced_accuracy=bacc, auc=auc)

    if model == "rf":
        clf = RandomForestClassifier(n_estimators=200, random_state=0)
        clf.fit(Z_train, S_train)
        s_pred = clf.predict(Z_test)
        acc = float(accuracy_score(S_test, s_pred))
        bacc = float(balanced_accuracy_score(S_test, s_pred))
        auc = None
        if hasattr(clf, "predict_proba"):
            auc = _safe_auc(S_test, clf.predict_proba(Z_test)[:, 1])
        return LeakageMetrics(model=model, accuracy=acc, balanced_accuracy=bacc, auc=auc)

    raise ValueError(f"Unsupported downstream model for leakage: {model}")


def eval_fairness(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    S: np.ndarray,
) -> FairnessMetrics:
    """
    Compute fairness metrics: DP gap, EO gap and Accuracy Parity.
    """
    y_pred = y_pred.astype(int)
    y_true = y_true.astype(int)
    S = S.astype(int)

    # Demographic Parity gap
    s0_mask = S == 0
    s1_mask = S == 1

    if s0_mask.sum() == 0 or s1_mask.sum() == 0:
        dp_gap = 0.0
    else:
        p_y1_s0 = float((y_pred[s0_mask] == 1).sum() / s0_mask.sum())
        p_y1_s1 = float((y_pred[s1_mask] == 1).sum() / s1_mask.sum())
        dp_gap = abs(p_y1_s0 - p_y1_s1)

    # Equalized Odds gap
    eo_gaps = []
    for y_val in [0, 1]:
        y_mask = y_true == y_val
        if y_mask.sum() == 0:
            continue
        s0_y_mask = s0_mask & y_mask
        s1_y_mask = s1_mask & y_mask

        if s0_y_mask.sum() == 0 or s1_y_mask.sum() == 0:
            continue

        p_y1_y0_s0 = float((y_pred[s0_y_mask] == 1).sum() / s0_y_mask.sum())
        p_y1_y0_s1 = float((y_pred[s1_y_mask] == 1).sum() / s1_y_mask.sum())
        eo_gaps.append(abs(p_y1_y0_s0 - p_y1_y0_s1))

    eo_gap = max(eo_gaps) if eo_gaps else 0.0

    # Accuracy Parity
    mask_s0 = S == 0
    mask_s1 = S == 1

    acc_s0 = (y_pred[mask_s0] == y_true[mask_s0]
              ).mean() if mask_s0.any() else 0.0
    acc_s1 = (y_pred[mask_s1] == y_true[mask_s1]
              ).mean() if mask_s1.any() else 0.0

    acc_parity_gap = abs(acc_s0 - acc_s1)

    return FairnessMetrics(dp_gap=dp_gap, eo_gap=eo_gap, acc_parity_gap=acc_parity_gap)


def as_flat_dict(obj: Any, prefix: str) -> dict[str, Any]:
    d = {}
    for k, v in obj.__dict__.items():
        d[f"{prefix}{k}"] = v
    return d
