from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetConfig:
    # Konfigurácia načítania datasetu z CSV
    path: str                         # cesta k súboru
    sep: str = ","                    # oddeľovač
    encoding: Optional[str] = None    # kódovanie (None = nechá rozhodnúť pandas)


class DataLoader:
    def __init__(self, config: DatasetConfig):
        self.config = config           # uložíme config, aby sa dal ľahko zmeniť dataset

    def load(self) -> pd.DataFrame:
        # Načítame CSV do DataFrame
        df = pd.read_csv(
            self.config.path,
            sep=self.config.sep,
            encoding=self.config.encoding
        )
        # Ochrana pred prázdnym súborom / chybným filtrom
        if df.empty:
            raise ValueError("Načítaný dataset je prázdny.")
        return df


class TrainTestSplitter:
    def __init__(self, test_size: float = 0.3, seed: int = 42, stratify_col: Optional[str] = None):
        # test_size musí byť v (0,1), inak split nedáva zmysel
        if not (0.0 < test_size < 1.0):
            raise ValueError("test_size musí byť v (0, 1).")
        self.test_size = float(test_size)       # podiel dát pre test
        self.seed = int(seed)                   # seed pre náhodný split
        self.stratify_col = stratify_col        # názov stĺpca pre stratifikáciu (napr. target)

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(self.seed)

        # Bez stratifikácie: jednoduché premiešanie indexov a rozdelenie
        if self.stratify_col is None:
            idx = np.arange(len(df))
            rng.shuffle(idx)
            n_test = int(round(len(df) * self.test_size))
            test_idx = idx[:n_test]
            train_idx = idx[n_test:]
            return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

        # Stratifikácia: udržíme približne rovnaké zastúpenie tried v train/test
        if self.stratify_col not in df.columns:
            raise ValueError(f"stratify_col '{self.stratify_col}' chýba v dátach.")

        train_parts = []
        test_parts = []

        # Rozdelíme dáta po skupinách (podľa tried)
        for _, sub in df.groupby(self.stratify_col):
            idx = sub.index.to_numpy()
            rng.shuffle(idx)
            n_test = int(round(len(idx) * self.test_size))
            test_idx = idx[:n_test]
            train_idx = idx[n_test:]
            test_parts.append(df.loc[test_idx])
            train_parts.append(df.loc[train_idx])

        # Poskladáme train/test a ešte premiešame riadky (aby neboli bloky po triedach)
        train_df = pd.concat(train_parts, axis=0).sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        test_df = pd.concat(test_parts, axis=0).sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        return train_df, test_df
