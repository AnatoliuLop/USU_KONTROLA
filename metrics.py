from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


class Metrics:
    @staticmethod
    def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # Accuracy = podiel správnych predikcií
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true a y_pred musia mať rovnaký tvar.")
        return float(np.mean(y_true == y_pred))

    @staticmethod
    def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
        # Confusion matrix (n_classes x n_classes):
        # riadok = skutočná trieda, stĺpec = predikovaná trieda
        cm = np.zeros((n_classes, n_classes), dtype=np.int64)
        for t, p in zip(y_true.tolist(), y_pred.tolist()):
            cm[int(t), int(p)] += 1
        return cm

    @staticmethod
    def pretty_confusion_matrix(cm: np.ndarray, int_to_label: Dict[int, str]) -> pd.DataFrame:
        # Pekné zobrazenie confusion matrix ako DataFrame s popismi tried
        labels = [int_to_label[i] for i in range(cm.shape[0])]
        return pd.DataFrame(cm, index=[f"true:{l}" for l in labels], columns=[f"pred:{l}" for l in labels])

    # ====== NEW: multi-class metrics ======

    @staticmethod
    def precision_recall_f1_macro_from_cm(cm: np.ndarray) -> dict:
        """
        Macro-averaged Precision/Recall/F1 pre multi-class.
        Výpočty idú z confusion matrix.

        Poznámka:
        - Precision_k = TP_k / (TP_k + FP_k)
        - Recall_k    = TP_k / (TP_k + FN_k)
        - F1_k        = 2 * P_k * R_k / (P_k + R_k)
        - Macro = priemer cez triedy (všetky triedy majú rovnakú váhu)
        """
        # Overíme, že cm je štvorcová matica
        if not isinstance(cm, np.ndarray) or cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
            raise ValueError("cm musí byť štvorcová numpy matica (n_classes x n_classes).")

        n_classes = cm.shape[0]
        precisions = []
        recalls = []
        f1s = []

        # Pre každú triedu k vyberieme TP/FP/FN z confusion matrix
        for k in range(n_classes):
            tp = float(cm[k, k])
            fp = float(np.sum(cm[:, k]) - tp)   # všetko predikované ako k mínus TP
            fn = float(np.sum(cm[k, :]) - tp)   # všetko skutočné k mínus TP

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

        # Priemer cez triedy (macro)
        return {
            "macro_precision": float(np.mean(precisions)),
            "macro_recall": float(np.mean(recalls)),
            "macro_f1": float(np.mean(f1s)),
        }

    @staticmethod
    def balanced_accuracy_from_cm(cm: np.ndarray) -> float:
        """
        Balanced accuracy = priemerný recall cez triedy (teda macro-recall).

        Použitie:
        - vhodné, keď sú triedy nevyvážené (class imbalance),
          lebo obyčajná accuracy môže byť zavádzajúca.
        """
        scores = Metrics.precision_recall_f1_macro_from_cm(cm)
        return float(scores["macro_recall"])
