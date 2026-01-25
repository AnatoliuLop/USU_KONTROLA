
## Problem statement

Single decision trees are high-variance models.
Small changes in the training data can lead to very different tree structures,
which often results in overfitting and unstable performance on unseen data.

The goal of this project is to reduce variance and improve generalization
by applying the Bagging (Bootstrap Aggregating) ensemble method.

---

## Proposed solution

We implement a Bagging ensemble over a custom CART-like decision tree
using Gini impurity for multi-class classification.

Each tree is trained on a bootstrap sample of the training data,
and final predictions are obtained via majority voting.

The project focuses on experimental analysis of how different parameters
influence model performance.

---

## Pipeline overview

1. Load dataset from CSV  
2. Train/Test split with stratification by class  
3. Preprocessing:
   - numeric features converted to float
   - categorical features encoded using one-hot encoding (trained only on TRAIN)
   - target labels encoded using label encoding (trained only on TRAIN)
4. Train a single decision tree (baseline)
5. Train a Bagging ensemble
6. Evaluate using:
   - Accuracy
   - Macro-F1
   - Confusion Matrix
   - Out-Of-Bag (OOB) accuracy
7. Analyze Bagging error curves for different numbers of trees

---

## Experiments

Three experimental configurations were evaluated:

### 1. Baseline (tree depth = 6)
- deeper decision tree
- full bootstrap sample (sample_frac = 1.0)

### 2. Shallower tree (tree depth = 4)
- reduced model complexity
- better generalization for a single tree

### 3. Subsampled Bagging (sample_frac = 0.7)
- each tree trained on only 70% of training data
- increased diversity between trees

For each configuration, Bagging was evaluated for:
B = [1, 5, 10, 25, 50, 100, 200]

---

## Results

### Baseline (depth = 6)
![Baseline depth6](results/baseline_depth6_Bcurve_bagging_curve.png)

The test error decreases as the number of trees increases.
OOB error closely follows test error, confirming OOB as a reliable estimator.

---

### Shallower tree (depth = 4)
![Shallower depth4](results/shallower_depth4_bagging_curve.png)

Shallower trees generalize better on their own,
and Bagging further stabilizes their performance.

---

### Subsampled Bagging (sample_frac = 0.7)
![Subsample 70%](results/subsample_70pct_bagging_curve.png)

Reducing the bootstrap sample size increases tree diversity.
Despite weaker individual trees, the ensemble achieves better generalization.

---

## Key findings

- Bagging consistently outperforms a single decision tree.
- Reducing tree depth helps prevent overfitting.
- Using sample_frac < 1.0 can improve ensemble performance by increasing diversity.
- OOB accuracy provides a good approximation of test accuracy.
- Performance saturates after a certain number of trees.

---

## Technologies used

- Python
- NumPy
- Pandas
- Matplotlib

---

