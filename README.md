# 🏦 Bank Fraud Detection — Classical ML vs. Neural Networks

Binary classification of fraudulent banking transactions, comparing Logistic Regression, Random Forest and a Multilayer Perceptron (MLP) under the same conditions, against simple single-variable baselines.

**Key finding:** all models perform almost identically (ROC-AUC 0.97–0.98), and a simple threshold on a single variable matches or beats them. The project shows how to detect when added model complexity is not justified.

## The problem

Banks need to stop fraudulent transactions without blocking legitimate customers. The dataset has 10,000 transactions with 20 variables (amount, device risk, login attempts, geolocation, payment channel, authentication type, security flags, etc.) and an imbalanced target: **12.5% fraud**.

*Data source:* the dataset was provided by the instructor of the Development of AI Systems course (IFTS N°11). Its original source is unknown; it may come from a public repository such as Kaggle.

In fraud detection, **recall** (the share of fraud the model catches) is the key metric, balanced against **precision** (how many alerts are real fraud).

## Approach

The work was developed in two courses using the same dataset, then consolidated:

| Notebook | Content |
|---|---|
| [`01_classical_models_logreg_rf.ipynb`](notebooks/01_classical_models_logreg_rf.ipynb) | Full EDA, preprocessing pipeline, Logistic Regression and Random Forest, stratified cross-validation, ROC/AUC, model selection |
| [`02_neural_network_mlp.ipynb`](notebooks/02_neural_network_mlp.ipynb) | Neural network (scikit-learn MLPClassifier) with hyperparameter tuning via RandomizedSearchCV optimizing F1 |
| [`03_model_comparison_and_baseline.ipynb`](notebooks/03_model_comparison_and_baseline.ipynb) | Side-by-side comparison of all models on the same split, single-variable baselines and decision-threshold analysis |

Common setup: stratified 80/20 train/test split, `StandardScaler` for numeric variables, `OneHotEncoder` for categorical ones, and no removal of outliers (96% of the extreme `anomaly_score` values are real fraud).

## Results (test set, 2,000 transactions)

| Model | Variables | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Rule: `anomaly_score ≥ 0.62` | 1 | **0.980** | **0.879** | 0.786 | **0.868** | **0.825** |
| Logistic Regression (anomaly_score only) | 1 | **0.980** | **0.879** | **0.843** | 0.752 | 0.795 |
| Logistic Regression | All | 0.979 | 0.872 | 0.840 | 0.776 | 0.807 |
| Random Forest | All | 0.974 | 0.862 | 0.829 | 0.796 | 0.812 |
| Neural Network MLP (16, 8) | All | 0.975 | 0.856 | 0.814 | 0.752 | 0.782 |

The rule's threshold was selected on the training set only. Metrics for the trained models use a 0.5 threshold. Small differences with notebooks 01 and 02 come from minor configuration changes (e.g., early stopping in the MLP).

![ROC and Precision-Recall curves](images/roc_pr_comparison.png)

## What the results mean

1. **The signal lives in one variable.** EDA showed `anomaly_score` is the only variable related to fraud (Pearson 0.67); every other variable is close to 0. More flexible models find nothing extra because there is nothing extra to find.
2. **Complexity is not justified here.** Random Forest and the neural network add cost and lose interpretability without improving results. The recommended production choice is **Logistic Regression**.
3. **The threshold is a business decision.** Moving the threshold trades fraud caught for alerts to review:

| Recall target | Precision | Alerts per 1,000 transactions |
|---|---:|---:|
| 80% | 0.82 | 122 |
| 90% | 0.72 | 156 |
| 95% | 0.62 | 191 |

![Threshold trade-off](images/threshold_tradeoff.png)

## Limitations & next steps

- **The dataset appears synthetic:** near-uniform distributions and no correlation between predictors. Results should not be extrapolated to real banking data.
- **Dependency on `anomaly_score`:** in practice this would be the output of another detection system, so the model inherits its errors and needs it available at transaction time.
- **Next:** cost-based threshold selection, validation on a real-world fraud dataset, and feature attribution with SHAP.

## Repository structure

```
├── data/banking_transactions.csv
├── notebooks/
│   ├── 01_classical_models_logreg_rf.ipynb   # Spanish
│   ├── 02_neural_network_mlp.ipynb           # Spanish
│   └── 03_model_comparison_and_baseline.ipynb # Spanish
├── images/
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/03_model_comparison_and_baseline.ipynb
```

Notebooks 01 and 02 were developed in Google Colab; update the dataset path in their loading cell to `../data/banking_transactions.csv` to run them locally.

## Context

Notebook 01 is my final project for the Machine Learning course at Talento Tech (Buenos Aires Aprende, 2026). Notebook 02 is my second-term project for the Development of AI Systems course in the Higher Technical Degree in Data Science & AI at IFTS N°11. Both are individual work.

**Tech stack:** Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Plotly

---
👤 **Pedro Casa** — [LinkedIn](https://www.linkedin.com/in/pedroecasa/)
