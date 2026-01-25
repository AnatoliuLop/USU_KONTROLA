from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np


class BaggingClassifier:
    """
    Bagging pre klasifikáciu (majority vote) nad ľubovoľným základným estimatorom,
    ktorý má metódy:
      - fit(X: np.ndarray, y: np.ndarray) -> self
      - predict(X: np.ndarray) -> np.ndarray (int triedy 0..K-1)
      - get_params() -> dict (ideálne)
    """

    def __init__(
        self,
        base_estimator: Any,
        n_estimators: int = 100,
        bootstrap: bool = True,
        sample_frac: float = 1.0,
        random_state: int = 42,
    ):
        # Kontrola základných hyperparametrov, aby sme chybu chytili hneď na začiatku
        if n_estimators < 1:
            raise ValueError("n_estimators má byť >= 1")
        if not (0.0 < sample_frac <= 1.0):
            raise ValueError("sample_frac má byť v (0, 1]")

        # Uloženie konfigurácie baggingu
        self.base_estimator = base_estimator                 # “základný” model (napr. 1 rozhodovací strom)
        self.n_estimators = int(n_estimators)               # počet modelov v ansámbli (B)
        self.bootstrap = bool(bootstrap)                    # či vzorkujeme s opakovaním (bootstrap)
        self.sample_frac = float(sample_frac)               # aká veľká má byť bootstrap vzorka (podiel z n)
        self.random_state = int(random_state)               # seed pre reprodukovateľnosť

        # Trénované modely v ansámbli
        self.estimators_: List[Any] = []

        # Indexy OOB (out-of-bag) prvkov pre každý estimator (použije sa na OOB accuracy)
        self.oob_indices_: List[np.ndarray] = []

        # Počet tried (K) – určí sa z y počas fit()
        self.n_classes_: Optional[int] = None

        # Interný flag, aby predict() vedel, či už bolo fit() zavolané
        self._is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingClassifier":
        # Overíme vstupy (typ, rozmery, konzistentnosť)
        self._validate_xy(X, y)

        n = X.shape[0]                                      # počet tréningových vzoriek
        rng = np.random.default_rng(self.random_state)      # RNG objekt pre stabilné a moderné generovanie

        # Očakávame, že triedy sú enkódované ako 0..K-1 (celé čísla)
        y_max = int(np.max(y))
        if y_max < 1:
            raise ValueError("BaggingClassifier: potrebujeme minimálne 2 triedy.")
        self.n_classes_ = y_max + 1                          # K = max(y)+1 pri 0-indexovaní tried

        # Veľkosť bootstrap vzorky m = round(n * sample_frac), minimálne 1
        m = int(round(n * self.sample_frac))
        m = max(1, m)

        # Reset stavu pri opätovnom fitovaní
        self.estimators_.clear()
        self.oob_indices_.clear()

        # Trénujeme B základných estimatorov
        for b in range(self.n_estimators):
            if self.bootstrap:
                # Bootstrap: vyberáme m indexov s opakovaním (môžu sa opakovať)
                idx = rng.integers(0, n, size=m, endpoint=False)

                # OOB: vzorky, ktoré sa do bootstrap vzorky nedostali ani raz
                unique_idx = np.unique(idx)
                oob_mask = np.ones(n, dtype=bool)
                oob_mask[unique_idx] = False
                oob_idx = np.nonzero(oob_mask)[0]
            else:
                # Bez bootstrapu: náhodný výber bez opakovania
                if m > n:
                    raise ValueError("sample_frac je príliš veľký pre bootstrap=False")
                idx = rng.choice(n, size=m, replace=False)

                # Keď nie je bootstrap, OOB v klasickom zmysle neexistuje
                oob_idx = np.array([], dtype=np.int64)

            # Vytvoríme “fresh” kópiu základného estimatoru a nastavíme seed (ak sa dá)
            # seed sa mení s b, aby stromy neboli identické
            est = self._clone_base(self.base_estimator, seed=self.random_state + b + 1)

            # Fit základného estimatoru na vybranej vzorke
            est.fit(X[idx], y[idx])

            # Uložíme model aj jeho OOB indexy
            self.estimators_.append(est)
            self.oob_indices_.append(oob_idx)

        # Označíme ako natrénované
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Bez fit() nemáme n_classes_ ani estimátory → nedáva zmysel predikovať
        if not self._is_fitted or self.n_classes_ is None:
            raise RuntimeError("BaggingClassifier nie je natrénovaný: zavolaj fit() najprv.")
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            raise ValueError("X musí byť numpy 2D pole.")

        # all_preds má tvar (B, n_samples) = predikcie každého stromu pre každý vzor
        all_preds = np.empty((len(self.estimators_), X.shape[0]), dtype=np.int64)
        for i, est in enumerate(self.estimators_):
            p = est.predict(X)

            # Základný estimator musí vrátiť 1D pole dĺžky n_samples
            if not isinstance(p, np.ndarray) or p.ndim != 1:
                raise RuntimeError("base_estimator.predict musí vracať 1D numpy array.")
            all_preds[i] = p.astype(np.int64, copy=False)

        # Majority vote: pre každý vzor j spočítame hlasy tried a zoberieme argmax
        out = np.empty(X.shape[0], dtype=np.int64)
        for j in range(X.shape[0]):
            # bincount spočíta počet výskytov tried (hlasov) pre vzor j
            votes = np.bincount(all_preds[:, j], minlength=self.n_classes_)
            out[j] = int(np.argmax(votes))
        return out

    def oob_accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        # OOB accuracy má význam len po fit() a len pri bootstrap=True
        if not self._is_fitted or self.n_classes_ is None:
            raise RuntimeError("BaggingClassifier nie je natrénovaný.")
        if not self.bootstrap:
            raise RuntimeError("OOB je dostupné iba keď bootstrap=True.")

        n = X.shape[0]
        # votes[i] = zoznam hlasov (predikcií) pre i-ty vzor od stromov, kde bol i OOB
        votes = [list() for _ in range(n)]

        # Pre každý estimator spravíme predikcie len na jeho OOB vzorkách
        for est, oob_idx in zip(self.estimators_, self.oob_indices_):
            if oob_idx.size == 0:
                continue
            preds = est.predict(X[oob_idx])
            for i, p in zip(oob_idx.tolist(), preds.tolist()):
                votes[i].append(int(p))

        # Zložíme finálnu OOB predikciu pre každý vzor ako majority vote z jeho OOB hlasov
        y_oob_pred = np.full(n, -1, dtype=np.int64)  # -1 znamená: nemáme OOB predikciu
        for i in range(n):
            if votes[i]:
                counts = np.bincount(np.array(votes[i], dtype=np.int64), minlength=self.n_classes_)
                y_oob_pred[i] = int(np.argmax(counts))

        # Berieme len tie vzory, ktoré majú aspoň 1 OOB hlas
        mask = y_oob_pred != -1
        if not np.any(mask):
            raise RuntimeError("Neexistuje ani jedna OOB predikcia.")

        # OOB accuracy = priemer správnosti na OOB maskovaných vzoroch
        return float(np.mean(y_oob_pred[mask] == y[mask]))

    @staticmethod
    def _clone_base(base: Any, seed: int) -> Any:
        # Cieľ: vytvoriť nový objekt toho istého typu ako base_estimator
        # a preniesť mu parametre (najlepšie cez get_params()).
        cls = base.__class__

        # Ak estimator podporuje scikit-learn štýl get_params(), je to najčistejšie riešenie
        if hasattr(base, "get_params") and callable(getattr(base, "get_params")):
            params: Dict[str, Any] = dict(base.get_params())  # type: ignore

            # Ak má parameter random_state, nastavíme ho, aby sa modely líšili
            if "random_state" in params:
                params["random_state"] = seed
            return cls(**params)

        # Fallback: skúšame odhadnúť parametre z __dict__ (menej robustné)
        d = getattr(base, "__dict__", {})
        guess_params = {}

        # Berieme len typické hyperparametre stromu (aby sme nerobili deep copy celého stavu)
        for k in ["max_depth", "min_samples_split", "min_samples_leaf", "max_features", "random_state"]:
            if k in d:
                guess_params[k] = d[k]

        # seed nastavíme aj tu (ak existuje)
        if "random_state" in guess_params:
            guess_params["random_state"] = seed
        return cls(**guess_params)

    @staticmethod
    def _validate_xy(X: np.ndarray, y: np.ndarray) -> None:
        # Kontrola typov a rozmerov vstupov (defenzívne programovanie)
        if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
            raise TypeError("X a y musia byť numpy polia.")
        if X.ndim != 2:
            raise ValueError("X musí byť 2D pole.")
        if y.ndim != 1:
            raise ValueError("y musí byť 1D pole.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X a y musia mať rovnaký počet riadkov.")
