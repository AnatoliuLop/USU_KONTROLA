from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetConfig:
    path: str
    sep: str = ","
    encoding: Optional[str] = None


class DataLoader:
    def __init__(self, config: DatasetConfig):
        self.config = config

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(
            self.config.path,
            sep=self.config.sep,
            encoding=self.config.encoding
        )
        if df.empty:
            raise ValueError("Загруженный датасет пустой.")
        return df


class TrainTestSplitter:
    def __init__(self, test_size: float = 0.3, seed: int = 42, stratify_col: Optional[str] = None):
        if not (0.0 < test_size < 1.0):
            raise ValueError("test_size должен быть в (0, 1).")
        self.test_size = float(test_size)
        self.seed = int(seed)
        self.stratify_col = stratify_col

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(self.seed)

        if self.stratify_col is None:
            idx = np.arange(len(df))
            rng.shuffle(idx)
            n_test = int(round(len(df) * self.test_size))
            test_idx = idx[:n_test]
            train_idx = idx[n_test:]
            return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

        if self.stratify_col not in df.columns:
            raise ValueError(f"stratify_col '{self.stratify_col}' отсутствует в данных.")

        train_parts = []
        test_parts = []

        for _, sub in df.groupby(self.stratify_col):
            idx = sub.index.to_numpy()
            rng.shuffle(idx)
            n_test = int(round(len(idx) * self.test_size))
            test_idx = idx[:n_test]
            train_idx = idx[n_test:]
            test_parts.append(df.loc[test_idx])
            train_parts.append(df.loc[train_idx])

        train_df = pd.concat(train_parts, axis=0).sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        test_df = pd.concat(test_parts, axis=0).sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        return train_df, test_df
