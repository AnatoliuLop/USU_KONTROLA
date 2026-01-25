from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PreprocessSpec:
    # Špecifikácia: čo je target a ktoré stĺpce sú numerické/kategóriálne
    target_col: str
    numeric_cols: List[str]
    categorical_cols: List[str]


class OneHotEncoderTrainOnly:
    """
    One-hot encoder, ktorý sa učí kategórie iba na TRAIN.
    Na TEST: neznáme kategórie -> v celej skupine ostanú samé nuly.

    Prečo:
    - aby sme nemali data leakage (test nesmie ovplyvniť mapovanie kategórií)
    - aby sme mali fixný počet feature-ov po fit() na train
    """
    def __init__(self, categorical_cols: List[str]):
        self.categorical_cols = list(categorical_cols)      # stĺpce, ktoré kódujeme
        self.categories_: Dict[str, List[str]] = {}         # {col: [kategórie z train]}
        self.output_columns_: List[str] = []                # výsledné názvy one-hot stĺpcov
        self._is_fitted = False                             # flag: či je encoder natrénovaný

    def fit(self, df: pd.DataFrame) -> "OneHotEncoderTrainOnly":
        # Vypočítame a uložíme všetky kategórie pre každý stĺpec z TRAIN dát
        self.categories_.clear()
        for col in self.categorical_cols:
            if col not in df.columns:
                raise ValueError(f"Stĺpec '{col}' sa nenašiel v dátach.")
            cats = df[col].astype(str).unique().tolist()    # unikátne hodnoty ako string
            cats = sorted(cats)                             # stabilné poradie kategórií
            self.categories_[col] = cats

        # Vygenerujeme mená výstupných stĺpcov vo formáte col__category
        out_cols: List[str] = []
        for col in self.categorical_cols:
            for cat in self.categories_[col]:
                out_cols.append(f"{col}__{cat}")
        self.output_columns_ = out_cols
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        # Bez fit() nepoznáme kategórie → nemožno transformovať
        if not self._is_fitted:
            raise RuntimeError("OneHotEncoderTrainOnly nie je natrénovaný: zavolaj fit(train_df) najprv.")

        # Overíme, že stĺpce existujú aj v test/nových dátach
        for col in self.categorical_cols:
            if col not in df.columns:
                raise ValueError(f"Stĺpec '{col}' sa nenašiel v dátach.")

        # Vytvoríme one-hot stĺpce ako {nazov_stlpca: 0/1 vektor}
        encoded = {}
        for col in self.categorical_cols:
            values = df[col].astype(str).to_numpy()
            for cat in self.categories_[col]:
                encoded[f"{col}__{cat}"] = (values == cat).astype(np.int32)

        # Výsledok ako DataFrame s rovnakým indexom ako df
        return pd.DataFrame(encoded, index=df.index)


class LabelEncoderTrainOnly:
    """
    Labely tried učíme na TRAIN, na TEST neznáme labely -> chyba.

    Prečo:
    - ak sa v TEST objaví trieda, ktorú model nikdy nevidel v TRAIN,
      vyhodnotenie by nedávalo zmysel (a je to problém dát).
    """
    def __init__(self):
        self.label_to_int_: Dict[str, int] = {}             # mapovanie label -> int
        self.int_to_label_: Dict[int, str] = {}             # spätné mapovanie int -> label
        self._is_fitted = False

    def fit(self, y: pd.Series) -> "LabelEncoderTrainOnly":
        # Zoberieme unikátne triedy z TRAIN, zoradíme a priradíme 0..K-1
        labels = sorted(list(set(y.astype(str).to_list())))
        self.label_to_int_ = {lab: i for i, lab in enumerate(labels)}
        self.int_to_label_ = {i: lab for lab, i in self.label_to_int_.items()}
        self._is_fitted = True
        return self

    def transform(self, y: pd.Series) -> np.ndarray:
        # Bez fit() nepoznáme mapovanie
        if not self._is_fitted:
            raise RuntimeError("LabelEncoderTrainOnly nie je natrénovaný: zavolaj fit(y_train) najprv.")
        y_list = y.astype(str).to_list()
        out = np.empty(len(y_list), dtype=np.int64)

        # Pre každý label vrátime jeho int kód
        for i, lab in enumerate(y_list):
            if lab not in self.label_to_int_:
                raise ValueError(f"V TEST sa objavil label, ktorý nie je v TRAIN: '{lab}'")
            out[i] = self.label_to_int_[lab]
        return out


class Preprocessor:
    def __init__(self, spec: PreprocessSpec):
        # Držíme špecifikáciu (stĺpce) a enkódery (OHE + label encoder)
        self.spec = spec
        self.ohe = OneHotEncoderTrainOnly(spec.categorical_cols)
        self.le = LabelEncoderTrainOnly()
        self.feature_names_: List[str] = []                # finálny zoznam feature názvov (poradie!)
        self._is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "Preprocessor":
        # Skontrolujeme, že train_df obsahuje všetky požadované stĺpce
        self._validate_required_columns(train_df)

        # Types: numerické na čísla, kategórie + target na string (stabilné správanie)
        for c in self.spec.numeric_cols:
            train_df[c] = pd.to_numeric(train_df[c], errors="raise")
        for c in self.spec.categorical_cols + [self.spec.target_col]:
            train_df[c] = train_df[c].astype(str)

        # Fit encoders on train: OHE kategórie + label encoder pre target
        self.ohe.fit(train_df)
        self.le.fit(train_df[self.spec.target_col])

        # Zložíme finálne feature names: numeric + one-hot
        self.feature_names_ = list(self.spec.numeric_cols) + list(self.ohe.output_columns_)
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        # Bez fit() nevieme poradie stĺpcov a mapovania
        if not self._is_fitted:
            raise RuntimeError("Preprocessor nie je natrénovaný: zavolaj fit(train_df) najprv.")

        self._validate_required_columns(df)

        # Enforce types: numerické do float (aby strom pracoval s číslami)
        num = df[self.spec.numeric_cols].astype(float).reset_index(drop=True)

        # One-hot transform pre kategórie (neznáme kategórie → nulové vektory)
        cat = self.ohe.transform(df).reset_index(drop=True)

        # Spojíme num a cat do jednej tabuľky X
        X_df = pd.concat([num, cat], axis=1)

        # garantujeme rovnaký poriadok stĺpcov ako pri tréningu
        X_df = X_df[self.feature_names_]

        # Target y prevedieme na int kódy 0..K-1
        y = self.le.transform(df[self.spec.target_col])

        # Vrátime numpy matice/vectory pripravené pre model
        X = X_df.to_numpy(dtype=np.float64)
        return X, y

    def fit_transform(self, train_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        # Convenience: fit + transform na train
        self.fit(train_df)
        return self.transform(train_df)

    def _validate_required_columns(self, df: pd.DataFrame) -> None:
        # Overí, či všetky požadované stĺpce existujú
        required = self.spec.numeric_cols + self.spec.categorical_cols + [self.spec.target_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"V dátach chýbajú povinné stĺpce: {missing}")

    @property
    def label_to_int(self) -> Dict[str, int]:
        # Externý (bezpečný) prístup k mapovaniu label->int
        return dict(self.le.label_to_int_)

    @property
    def int_to_label(self) -> Dict[int, str]:
        # Externý (bezpečný) prístup k mapovaniu int->label
        return dict(self.le.int_to_label_)
