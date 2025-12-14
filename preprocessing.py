from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PreprocessSpec:
    target_col: str
    numeric_cols: List[str]
    categorical_cols: List[str]


class OneHotEncoderTrainOnly:
    """
    One-hot encoder, который учит категории только на TRAIN.
    На TEST неизвестные категории -> все нули в группе.
    """
    def __init__(self, categorical_cols: List[str]):
        self.categorical_cols = list(categorical_cols)
        self.categories_: Dict[str, List[str]] = {}
        self.output_columns_: List[str] = []
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> "OneHotEncoderTrainOnly":
        self.categories_.clear()
        for col in self.categorical_cols:
            if col not in df.columns:
                raise ValueError(f"Колонка '{col}' не найдена в данных.")
            cats = df[col].astype(str).unique().tolist()
            cats = sorted(cats)
            self.categories_[col] = cats

        out_cols: List[str] = []
        for col in self.categorical_cols:
            for cat in self.categories_[col]:
                out_cols.append(f"{col}__{cat}")
        self.output_columns_ = out_cols
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("OneHotEncoderTrainOnly не обучен: вызови fit(train_df) сначала.")

        for col in self.categorical_cols:
            if col not in df.columns:
                raise ValueError(f"Колонка '{col}' не найдена в данных.")

        encoded = {}
        for col in self.categorical_cols:
            values = df[col].astype(str).to_numpy()
            for cat in self.categories_[col]:
                encoded[f"{col}__{cat}"] = (values == cat).astype(np.int32)

        return pd.DataFrame(encoded, index=df.index)


class LabelEncoderTrainOnly:
    """
    Метки классов учим на TRAIN, на TEST неизвестные метки -> ошибка.
    """
    def __init__(self):
        self.label_to_int_: Dict[str, int] = {}
        self.int_to_label_: Dict[int, str] = {}
        self._is_fitted = False

    def fit(self, y: pd.Series) -> "LabelEncoderTrainOnly":
        labels = sorted(list(set(y.astype(str).to_list())))
        self.label_to_int_ = {lab: i for i, lab in enumerate(labels)}
        self.int_to_label_ = {i: lab for lab, i in self.label_to_int_.items()}
        self._is_fitted = True
        return self

    def transform(self, y: pd.Series) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("LabelEncoderTrainOnly не обучен: вызови fit(y_train) сначала.")
        y_list = y.astype(str).to_list()
        out = np.empty(len(y_list), dtype=np.int64)
        for i, lab in enumerate(y_list):
            if lab not in self.label_to_int_:
                raise ValueError(f"В TEST встретилась метка, которой нет в TRAIN: '{lab}'")
            out[i] = self.label_to_int_[lab]
        return out


class Preprocessor:
    def __init__(self, spec: PreprocessSpec):
        self.spec = spec
        self.ohe = OneHotEncoderTrainOnly(spec.categorical_cols)
        self.le = LabelEncoderTrainOnly()
        self.feature_names_: List[str] = []
        self._is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "Preprocessor":
        self._validate_required_columns(train_df)

        # Types
        for c in self.spec.numeric_cols:
            train_df[c] = pd.to_numeric(train_df[c], errors="raise")
        for c in self.spec.categorical_cols + [self.spec.target_col]:
            train_df[c] = train_df[c].astype(str)

        # Fit encoders on train
        self.ohe.fit(train_df)
        self.le.fit(train_df[self.spec.target_col])

        # Compose feature names (numeric + one-hot)
        self.feature_names_ = list(self.spec.numeric_cols) + list(self.ohe.output_columns_)
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        if not self._is_fitted:
            raise RuntimeError("Preprocessor не обучен: вызови fit(train_df) сначала.")

        self._validate_required_columns(df)

        # Enforce types
        num = df[self.spec.numeric_cols].astype(float).reset_index(drop=True)

        cat = self.ohe.transform(df).reset_index(drop=True)

        X_df = pd.concat([num, cat], axis=1)
        # гарантируем одинаковый порядок колонок
        X_df = X_df[self.feature_names_]

        y = self.le.transform(df[self.spec.target_col])
        X = X_df.to_numpy(dtype=np.float64)
        return X, y

    def fit_transform(self, train_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        self.fit(train_df)
        return self.transform(train_df)

    def _validate_required_columns(self, df: pd.DataFrame) -> None:
        required = self.spec.numeric_cols + self.spec.categorical_cols + [self.spec.target_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"В данных отсутствуют обязательные колонки: {missing}")

    @property
    def label_to_int(self) -> Dict[str, int]:
        return dict(self.le.label_to_int_)

    @property
    def int_to_label(self) -> Dict[int, str]:
        return dict(self.le.int_to_label_)
