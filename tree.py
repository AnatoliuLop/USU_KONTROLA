from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


def gini_from_counts(counts: np.ndarray) -> float:
    # Gini impurity zo počtov tried v uzle:
    # gini = 1 - sum_k (p_k^2)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    return float(1.0 - np.sum(p * p))


@dataclass
class TreeNode:
    # Interný uzol: informácia o splite (feature + threshold) a odkazy na deti
    feature_index: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None

    # List: predikcia (argmax) a počty tried, aby sme vedeli “prečo”
    prediction: Optional[int] = None
    class_counts: Optional[np.ndarray] = None

    # Debug info: hĺbka uzla, počet vzoriek a impurity
    depth: int = 0
    n_samples: int = 0
    impurity: float = 0.0


class DecisionTreeClassifierGini:
    """
    CART-like binárny strom pre klasifikáciu (Gini).
    """
    def __init__(
        self,
        max_depth: int = 6,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Optional[int] = None,
        random_state: int = 42
    ):
        # Validácia hyperparametrov (zabráni nelogickým konfiguráciám)
        if max_depth < 1:
            raise ValueError("max_depth musí byť >= 1")
        if min_samples_split < 2:
            raise ValueError("min_samples_split musí byť >= 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf musí byť >= 1")

        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.random_state = int(random_state)

        # Naučené informácie po fit()
        self.n_classes_: int = 0
        self.n_features_: int = 0
        self.root_: Optional[TreeNode] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifierGini":
        # Kontrola vstupov
        self._validate_xy(X, y)

        # Počet feature-ov a tried
        self.n_features_ = X.shape[1]
        self.n_classes_ = int(np.max(y)) + 1
        if self.n_classes_ < 2:
            raise ValueError("Potrebujeme minimálne 2 triedy.")

        rng = np.random.default_rng(self.random_state)

        def build_node(X_sub: np.ndarray, y_sub: np.ndarray, depth: int) -> TreeNode:
            # Vytvoríme uzol a uložíme jeho základné štatistiky
            node = TreeNode(depth=depth, n_samples=len(y_sub))
            counts = np.bincount(y_sub, minlength=self.n_classes_)
            node.class_counts = counts
            node.impurity = gini_from_counts(counts)
            node.prediction = int(np.argmax(counts))  # majority class

            # stopping podmienky (kedy uzol ostane listom)
            if depth >= self.max_depth:
                return node
            if len(y_sub) < self.min_samples_split:
                return node
            if np.count_nonzero(counts) == 1:
                return node

            # výber podmnožiny feature-ov (Random Subspace), ak max_features nie je None
            if self.max_features is None:
                feat_indices = np.arange(self.n_features_)
            else:
                m = int(self.max_features)
                if m < 1 or m > self.n_features_:
                    raise ValueError("max_features musí byť v [1, n_features].")
                feat_indices = rng.choice(self.n_features_, size=m, replace=False)

            # Nájdeme najlepší split podľa Gini gain
            best = self._best_split(X_sub, y_sub, feat_indices)
            if best is None:
                return node

            f_idx, thr, left_mask = best
            n_left = int(np.sum(left_mask))
            n_right = len(y_sub) - n_left

            # Kontrola min_samples_leaf pre obe strany
            if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                return node

            # Uložíme split a rekurzívne postavíme deti
            node.feature_index = f_idx
            node.threshold = thr
            node.left = build_node(X_sub[left_mask], y_sub[left_mask], depth + 1)
            node.right = build_node(X_sub[~left_mask], y_sub[~left_mask], depth + 1)
            return node

        # Root uzol od depth=0
        self.root_ = build_node(X, y, 0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Bez fit() nemáme root
        if self.root_ is None:
            raise RuntimeError("Strom nie je natrénovaný: zavolaj fit() najprv.")
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            raise ValueError("X musí byť numpy 2D pole.")

        # Predikcia po riadkoch: pre každý vzor prejdeme stromom po thresholodoch
        preds = np.empty(X.shape[0], dtype=np.int64)
        for i in range(X.shape[0]):
            preds[i] = self._predict_one(X[i], self.root_)
        return preds

    def _predict_one(self, x: np.ndarray, node: TreeNode) -> int:
        # Iteratívny zostup stromom až do listu
        while node.left is not None and node.right is not None and node.feature_index is not None and node.threshold is not None:
            if x[node.feature_index] < node.threshold:
                node = node.left
            else:
                node = node.right
        if node.prediction is None:
            raise RuntimeError("Poškodená štruktúra stromu: list bez prediction.")
        return int(node.prediction)

    def print_tree(self, feature_names: Optional[List[str]] = None, max_depth: int = 3) -> None:
        # Pomocná funkcia na výpis stromu (debug / prezentácia)
        if self.root_ is None:
            print("Tree is not fitted.")
            return

        def rec(n: TreeNode, indent: str) -> None:
            # Stop výpisu po max_depth, aby výstup nebol nekonečný
            if n.depth > max_depth:
                print(indent + "...")
                return

            counts = n.class_counts.tolist() if n.class_counts is not None else None

            # Ak nemáme split info, je to list
            if n.left is None or n.right is None or n.feature_index is None or n.threshold is None:
                print(indent + f"LEAF depth={n.depth} n={n.n_samples} gini={n.impurity:.4f} pred={n.prediction} counts={counts}")
                return

            # Názov feature-u: buď f{index}, alebo reálne meno z feature_names
            fname = f"f{n.feature_index}"
            if feature_names is not None and 0 <= n.feature_index < len(feature_names):
                fname = feature_names[n.feature_index]

            print(indent + f"NODE depth={n.depth} n={n.n_samples} gini={n.impurity:.4f} split: {fname} < {n.threshold:.6g}")
            rec(n.left, indent + "  L- ")
            rec(n.right, indent + "  R- ")

        rec(self.root_, "")

    def _best_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feat_indices: np.ndarray
    ) -> Optional[Tuple[int, float, np.ndarray]]:
        n = X.shape[0]
        if n <= 1:
            return None

        # Impurity rodiča (pred splitom)
        parent_counts = np.bincount(y, minlength=self.n_classes_)
        parent_impurity = gini_from_counts(parent_counts)
        if parent_impurity <= 0.0:
            return None

        # Budeme maximalizovať gain
        best_gain = 0.0
        best_feature: Optional[int] = None
        best_threshold: Optional[float] = None
        best_left_mask: Optional[np.ndarray] = None

        # Pre každý kandidátsky feature skúšame prahy medzi unikátnymi hodnotami
        for j in feat_indices:
            xj = X[:, j]

            # Stabilné triedenie (mergesort) – dôležité pri rovnakých hodnotách
            order = np.argsort(xj, kind="mergesort")
            x_sorted = xj[order]
            y_sorted = y[order]

            # Ak sú všetky hodnoty rovnaké, split nemá zmysel
            if x_sorted[0] == x_sorted[-1]:
                continue

            # Budeme “posúvať” hranicu splitu a udržiavať počty vľavo/vpravo
            left_counts = np.zeros(self.n_classes_, dtype=np.int64)
            right_counts = np.bincount(y_sorted, minlength=self.n_classes_).astype(np.int64)

            for i in range(0, n - 1):
                cls = int(y_sorted[i])
                left_counts[cls] += 1
                right_counts[cls] -= 1

                # Preskočíme prahy medzi rovnakými hodnotami (thr by sa nezmenil)
                if x_sorted[i] == x_sorted[i + 1]:
                    continue

                n_left = i + 1
                n_right = n - n_left

                # Dodržíme min_samples_leaf
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                # Výpočet weighted impurity po splite a zisk (gain)
                g_left = gini_from_counts(left_counts)
                g_right = gini_from_counts(right_counts)
                weighted = (n_left / n) * g_left + (n_right / n) * g_right
                gain = parent_impurity - weighted

                # Ak je gain lepší, uložíme výsledok
                if gain > best_gain:
                    best_gain = gain
                    best_feature = int(j)
                    thr = float((x_sorted[i] + x_sorted[i + 1]) / 2.0)  # prah medzi dvoma hodnotami
                    best_threshold = thr
                    best_left_mask = (xj < thr)

        # Ak sme nič nenašli, vrátime None
        if best_feature is None or best_threshold is None or best_left_mask is None:
            return None

        return best_feature, best_threshold, best_left_mask

    @staticmethod
    def _validate_xy(X: np.ndarray, y: np.ndarray) -> None:
        # Defenzívna kontrola vstupov
        if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
            raise TypeError("X a y musia byť numpy polia.")
        if X.ndim != 2:
            raise ValueError("X musí byť 2D pole.")
        if y.ndim != 1:
            raise ValueError("y musí byť 1D pole.")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X a y musia mať rovnaký počet riadkov.")

    def get_params(self) -> dict:
        # Parametre v štýle scikit-learn – BaggingClassifier ich použije na klonovanie
        return {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "random_state": self.random_state,
        }
