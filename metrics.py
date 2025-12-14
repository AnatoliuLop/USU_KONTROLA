from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


class Metrics:
    @staticmethod
    def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true и y_pred должны иметь одинаковую форму.")
        return float(np.mean(y_true == y_pred))

    @staticmethod
    def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)
        for t, p in zip(y_true.tolist(), y_pred.tolist()):
            cm[int(t), int(p)] += 1
        return cm

    @staticmethod
    def pretty_confusion_matrix(cm: np.ndarray, int_to_label: Dict[int, str]) -> pd.DataFrame:
        labels = [int_to_label[i] for i in range(cm.shape[0])]
        return pd.DataFrame(cm, index=[f"true:{l}" for l in labels], columns=[f"pred:{l}" for l in labels])
