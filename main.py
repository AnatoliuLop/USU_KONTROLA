from __future__ import annotations

import os
import csv
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from bagging import BaggingClassifier
from data_io import DatasetConfig, DataLoader, TrainTestSplitter
from preprocessing import PreprocessSpec, Preprocessor
from tree import DecisionTreeClassifierGini
from metrics import Metrics


def main() -> None:
    os.makedirs("results", exist_ok=True)

    # Ak True, tak vypíše confusion matrix aj pre každé B v bagging curve (môže byť veľa výpisov)
    PRINT_CURVE_CONFUSION = True

    # ====== Konfigurácia datasetu ======
    dataset = DatasetConfig(path="bag_5.csv", sep=",", encoding=None)

    # ====== Definícia experimentov (runs) ======
    # Každý run = jedna konfigurácia:
    # - vstupy (numeric/categorical stĺpce)
    # - parametre stromu
    # - parametre baggingu + zoznam B pre krivku
    runs = [
        {
            "run_name": "baseline_depth6_Bcurve",
            "spec": PreprocessSpec(
                target_col="price_class",
                numeric_cols=["x_1", "x_2", "x_3", "x_5", "x_6", "x_7", "x_9"],
                categorical_cols=["x_4", "x_8", "x_10"]
            ),
            "split": {"test_size": 0.30, "seed": 42},
            "tree": {"max_depth": 6, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": None, "random_state": 42},
            "bagging": {"n_estimators": 100, "bootstrap": True, "sample_frac": 1.0, "random_state": 42},
            "B_values": [1, 5, 10, 25, 50, 100, 200],
        },
        {
            "run_name": "shallower_depth4",
            "spec": PreprocessSpec(
                target_col="price_class",
                numeric_cols=["x_1", "x_2", "x_3", "x_5", "x_6", "x_7", "x_9"],
                categorical_cols=["x_4", "x_8", "x_10"]
            ),
            "split": {"test_size": 0.30, "seed": 42},
            "tree": {"max_depth": 4, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": None, "random_state": 42},
            "bagging": {"n_estimators": 100, "bootstrap": True, "sample_frac": 1.0, "random_state": 42},
            "B_values": [1, 5, 10, 25, 50, 100, 200],
        },
        {
            "run_name": "subsample_70pct",
            "spec": PreprocessSpec(
                target_col="price_class",
                numeric_cols=["x_1", "x_2", "x_3", "x_5", "x_6", "x_7", "x_9"],
                categorical_cols=["x_4", "x_8", "x_10"]
            ),
            "split": {"test_size": 0.30, "seed": 42},
            "tree": {"max_depth": 6, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": None, "random_state": 42},
            "bagging": {"n_estimators": 100, "bootstrap": True, "sample_frac": 0.7, "random_state": 42},
            "B_values": [1, 5, 10, 25, 50, 100, 200],
        },
    ]

    # ====== Načítanie dát (raz) ======
    df = DataLoader(dataset).load()

    # Sumarizačná tabuľka: jeden riadok na každý run
    summary_rows = []

    excel_path = "results/summary.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for run in runs:
            run_name = run["run_name"]
            spec: PreprocessSpec = run["spec"]

            print("\n" + "=" * 80)
            print(f"RUN: {run_name}")
            print("=" * 80)

            # ====== Vynútenie typov stĺpcov ======
            # Numeric -> čísla, categorical + target -> string
            for c in spec.numeric_cols:
                df[c] = pd.to_numeric(df[c], errors="raise")
            for c in spec.categorical_cols + [spec.target_col]:
                df[c] = df[c].astype(str)

            # ====== Split na train/test ======
            splitter = TrainTestSplitter(
                test_size=run["split"]["test_size"],
                seed=run["split"]["seed"],
                stratify_col=spec.target_col
            )
            train_df, test_df = splitter.split(df)

            print(f"Rozmery dát: total={len(df)} | train={len(train_df)} | test={len(test_df)}")
            print(f"Vstupy: numeric={len(spec.numeric_cols)} | categorical={len(spec.categorical_cols)} | target='{spec.target_col}'")

            # ====== Preprocessing ======
            # Fit len na TRAIN (aby nebol data leakage)
            prep = Preprocessor(spec).fit(train_df)
            X_train, y_train = prep.transform(train_df)
            X_test, y_test = prep.transform(test_df)

            print(f"Počet feature-ov po one-hot: {len(prep.feature_names_)}")
            print(f"Mapovanie tried (label->int): {prep.label_to_int}")

            # ====== Základný strom (Single Tree) ======
            base_tree = DecisionTreeClassifierGini(
                max_depth=run["tree"]["max_depth"],
                min_samples_split=run["tree"]["min_samples_split"],
                min_samples_leaf=run["tree"]["min_samples_leaf"],
                max_features=run["tree"]["max_features"],
                random_state=run["tree"]["random_state"],
            )

            print("\n--- Single Tree ---")
            print(
                "Parametre stromu: "
                f"max_depth={run['tree']['max_depth']}, "
                f"min_samples_split={run['tree']['min_samples_split']}, "
                f"min_samples_leaf={run['tree']['min_samples_leaf']}, "
                f"max_features={run['tree']['max_features']}"
            )

            base_tree.fit(X_train, y_train)
            pred_tree = base_tree.predict(X_test)

            acc_tree = Metrics.accuracy(y_test, pred_tree)
            cm_tree = Metrics.confusion_matrix(y_test, pred_tree, len(prep.label_to_int))
            prf_tree = Metrics.precision_recall_f1_macro_from_cm(cm_tree)

            print(f"Accuracy (test): {acc_tree:.6f}")
            print(f"Macro-F1 (test): {prf_tree['macro_f1']:.6f}")

            print("=== Confusion matrix ===")
            print(Metrics.pretty_confusion_matrix(cm_tree, prep.int_to_label).to_string())
            print()

            pretty_cm_tree = Metrics.pretty_confusion_matrix(cm_tree, prep.int_to_label)
            pretty_cm_tree.to_csv(f"results/{run_name}_confusion_single_tree.csv", index=True, encoding="utf-8")

            # ====== Bagging (pevný počet estimatorov) ======
            print("--- Bagging (fixed n_estimators) ---")
            print(
                "Parametre baggingu: "
                f"n_estimators={run['bagging']['n_estimators']}, "
                f"bootstrap={run['bagging']['bootstrap']}, "
                f"sample_frac={run['bagging']['sample_frac']}"
            )

            bag = BaggingClassifier(
                base_tree,
                n_estimators=run["bagging"]["n_estimators"],
                bootstrap=run["bagging"]["bootstrap"],
                sample_frac=run["bagging"]["sample_frac"],
                random_state=run["bagging"]["random_state"],
            )
            bag.fit(X_train, y_train)

            pred_bag = bag.predict(X_test)
            acc_bag = Metrics.accuracy(y_test, pred_bag)
            cm_bag = Metrics.confusion_matrix(y_test, pred_bag, len(prep.label_to_int))
            prf_bag = Metrics.precision_recall_f1_macro_from_cm(cm_bag)
            oob_acc = bag.oob_accuracy(X_train, y_train)

            print(f"Accuracy (test): {acc_bag:.6f}")
            print(f"Macro-F1 (test): {prf_bag['macro_f1']:.6f}")
            print(f"OOB Accuracy (train, out-of-bag): {oob_acc:.6f}")

            print("=== Confusion matrix ===")
            print(Metrics.pretty_confusion_matrix(cm_bag, prep.int_to_label).to_string())
            print()

            pretty_cm_bag = Metrics.pretty_confusion_matrix(cm_bag, prep.int_to_label)
            pretty_cm_bag.to_csv(f"results/{run_name}_confusion_bagging.csv", index=True, encoding="utf-8")

            # ====== Bagging curve (B vs error) ======
            print("--- Bagging curve (rôzne B) ---")
            B_values = run["B_values"]
            rows = []

            for B in B_values:
                bag_B = BaggingClassifier(
                    base_tree,
                    n_estimators=B,
                    bootstrap=run["bagging"]["bootstrap"],
                    sample_frac=run["bagging"]["sample_frac"],
                    random_state=run["bagging"]["random_state"],
                )
                bag_B.fit(X_train, y_train)

                pred_B = bag_B.predict(X_test)
                test_acc = Metrics.accuracy(y_test, pred_B)
                oob_acc_B = bag_B.oob_accuracy(X_train, y_train)

                test_err = float(1.0 - test_acc)
                oob_err = float(1.0 - oob_acc_B)

                print(f"B={B:3d} | test_acc={test_acc:.6f} | oob_acc={oob_acc_B:.6f} | test_err={test_err:.6f} | oob_err={oob_err:.6f}")

                if PRINT_CURVE_CONFUSION:
                    cm_B = Metrics.confusion_matrix(y_test, pred_B, len(prep.label_to_int))
                    print("=== Confusion matrix ===")
                    print(Metrics.pretty_confusion_matrix(cm_B, prep.int_to_label).to_string())
                    print()

                rows.append({
                    "B": int(B),
                    "test_acc": float(test_acc),
                    "oob_acc": float(oob_acc_B),
                    "test_error": float(test_err),
                    "oob_error": float(oob_err),
                })

            curve_df = pd.DataFrame(rows)
            curve_csv_path = f"results/{run_name}_bagging_curve.csv"
            curve_df.to_csv(curve_csv_path, index=False, encoding="utf-8")

            # ====== Plot (krivka) ======
            plt.figure()
            plt.plot(curve_df["B"].to_list(), curve_df["test_error"].to_list(), marker="o", label="Test Error")
            plt.plot(curve_df["B"].to_list(), curve_df["oob_error"].to_list(), marker="o", label="OOB Error")
            plt.xscale("log")
            plt.xlabel("Number of trees (B)")
            plt.ylabel("Error")
            plt.title(f"Bagging: Error vs Number of Trees ({run_name})")
            plt.legend()
            plt.grid(True)

            plot_path = f"results/{run_name}_bagging_curve.png"
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close()

            print(f"Uložené: {curve_csv_path}")
            print(f"Uložené: {plot_path}")

            # ====== Sumarizačný riadok (pre Excel summary) ======
            summary_rows.append({
                "run_name": run_name,
                "n_total": int(len(df)),
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                "n_numeric": int(len(spec.numeric_cols)),
                "n_categorical": int(len(spec.categorical_cols)),
                "n_features_total": int(len(prep.feature_names_)),
                "tree_max_depth": run["tree"]["max_depth"],
                "tree_min_samples_split": run["tree"]["min_samples_split"],
                "tree_min_samples_leaf": run["tree"]["min_samples_leaf"],
                "tree_max_features": run["tree"]["max_features"],
                "bag_n_estimators": run["bagging"]["n_estimators"],
                "bag_bootstrap": run["bagging"]["bootstrap"],
                "bag_sample_frac": run["bagging"]["sample_frac"],
                "test_acc_tree": float(acc_tree),
                "macro_f1_tree": float(prf_tree["macro_f1"]),
                "test_acc_bag": float(acc_bag),
                "macro_f1_bag": float(prf_bag["macro_f1"]),
                "oob_acc_bag": float(oob_acc),
                "curve_csv": curve_csv_path,
                "curve_png": plot_path,
            })

            # ====== Zápis do Excelu (samostatné listy) ======
            curve_df.to_excel(writer, sheet_name=f"{run_name}_curve", index=False)
            pretty_cm_tree.to_excel(writer, sheet_name=f"{run_name}_cm_tree")
            pretty_cm_bag.to_excel(writer, sheet_name=f"{run_name}_cm_bag")

        # ====== Finálny summary list ======
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_excel(writer, sheet_name="summary", index=False)

    print("\n" + "=" * 80)
    print(f"Uložené: {excel_path}")
    print("Uložené: results/<run_name>_bagging_curve.csv")
    print("Uložené: results/<run_name>_bagging_curve.png")
    print("Uložené: results/<run_name>_confusion_single_tree.csv")
    print("Uložené: results/<run_name>_confusion_bagging.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()
