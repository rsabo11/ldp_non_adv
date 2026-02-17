from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .preprocess import (
    preprocess_adult_without_S,
    preprocess_compas_without_S,
    preprocess_german_without_S,
    preprocess_communities_without_S,
)


DatasetName = Literal["adult", "compas", "german", "communities"]


@dataclass(frozen=True)
class DatasetBundle:
    name: DatasetName
    X: np.ndarray
    S: np.ndarray
    y: np.ndarray
    feature_names: list[str]


def load_dataset(name: DatasetName, data_root: str | Path) -> DatasetBundle:
    data_root = Path(data_root)
    if name == "adult":
        X, S, y, names = preprocess_adult_without_S(
            str(data_root / "adult.data"))
        return DatasetBundle(name=name, X=X, S=S, y=y, feature_names=list(names))
    if name == "compas":
        X, S, y, names = preprocess_compas_without_S(
            str(data_root / "compas-scores-two-years.csv")
        )
        return DatasetBundle(name=name, X=X, S=S, y=y, feature_names=list(names))
    if name == "german":
        X, S, y, names = preprocess_german_without_S(
            str(data_root / "german.data"))
        return DatasetBundle(name=name, X=X, S=S, y=y, feature_names=list(names))
    if name == "communities":
        X, S, y, names = preprocess_communities_without_S(
            str(data_root / "communities.data"))
        return DatasetBundle(name=name, X=X, S=S, y=y, feature_names=list(names))
    raise ValueError(f"Unknown dataset: {name}")
