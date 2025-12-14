from __future__ import annotations

import pandas as pd

from data_io import DatasetConfig, DataLoader, TrainTestSplitter
from preprocessing import PreprocessSpec, Preprocessor
from tree import DecisionTreeClassifierGini
from metrics import Metrics


def main() -> None:
    # ====== Настройки ======
    dataset = DatasetConfig(
        path="bag_5.csv",  
        sep=",",             # если табы: "\t"
        encoding=None
    )

    spec = PreprocessSpec(
        target_col="price_class",
        numeric_cols=["x_1", "x_2", "x_3", "x_5", "x_6", "x_7", "x_9"],
        categorical_cols=["x_4", "x_8", "x_10"]
    )

    splitter = TrainTestSplitter(test_size=0.30, seed=42, stratify_col=spec.target_col)

    tree = DecisionTreeClassifierGini(
        max_depth=6,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42
    )

    # ====== Загрузка ======
    df = DataLoader(dataset).load()

    # Мини-чистка типов (Preprocessor тоже проверит, но пусть будет явно)
    for c in spec.numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="raise")
    for c in spec.categorical_cols + [spec.target_col]:
        df[c] = df[c].astype(str)

    # ====== Split ======
    train_df, test_df = splitter.split(df)

    print("=== Размеры ===")
    print(f"Всего: {len(df)} | Train: {len(train_df)} | Test: {len(test_df)}")
    print("\n=== Распределение классов (train) ===")
    print(train_df[spec.target_col].value_counts(normalize=True).sort_index())
    print("\n=== Распределение классов (test) ===")
    print(test_df[spec.target_col].value_counts(normalize=True).sort_index())
    print()

    # ====== Preprocess ======
    prep = Preprocessor(spec).fit(train_df)
    X_train, y_train = prep.transform(train_df)
    X_test, y_test = prep.transform(test_df)

    print("=== Признаки ===")
    print(f"Числовых: {len(spec.numeric_cols)}")
    print(f"Категориальных: {len(spec.categorical_cols)}")
    print(f"Всего после one-hot: {len(prep.feature_names_)}")
    print(f"Маппинг классов: {prep.label_to_int}")
    print()

    # ====== Train tree ======
    tree.fit(X_train, y_train)

    # ====== Predict & Evaluate ======
    pred_train = tree.predict(X_train)
    pred_test = tree.predict(X_test)

    acc_train = Metrics.accuracy(y_train, pred_train)
    acc_test = Metrics.accuracy(y_test, pred_test)

    print("=== Результаты Single Tree ===")
    print(f"Train accuracy: {acc_train:.4f}")
    print(f"Test  accuracy: {acc_test:.4f}")
    print()

    cm = Metrics.confusion_matrix(y_test, pred_test, n_classes=len(prep.label_to_int))
    print("=== Confusion matrix ===")
    print(Metrics.pretty_confusion_matrix(cm, prep.int_to_label))
    print()

    print("=== Первые уровни дерева (для контролы розпрацования) ===")
    tree.print_tree(feature_names=prep.feature_names_, max_depth=3)


if __name__ == "__main__":
    main()
