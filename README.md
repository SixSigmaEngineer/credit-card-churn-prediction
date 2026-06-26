# Credit Card Customer Attrition Prediction

A card issuer is losing cardholders, eroding fee and interest revenue. This project builds and tunes **tree-based ensemble classifiers** to predict attrition and surface the behaviours that precede it.

> **Problem framing:** Optimise **recall** on the attrition class so at-risk customers can be retained proactively.

---

## Dataset

`data/BankChurners.csv` — **10,127 customers**, 20 predictors. Target = `Attrition_Flag`. Only **~16% churn**, so the data is meaningfully imbalanced (≈5:1).

Features span demographics (age, gender, income, card tier) and card behaviour (transaction count/amount, revolving balance, utilisation, months inactive, relationship count).

---

## Exploratory analysis

| Class imbalance | Behaviour by churn |
|---|---|
| ![Attrition distribution](images/target_distribution.png) | ![Transaction behaviour](images/transaction_behavior.png) |

![Churn drivers](images/churn_rate_drivers.png)

![Correlation heatmap](images/correlation_heatmap.png)

**Key signals:** customers with **low transaction count/amount**, **fewer product relationships**, and **more inactive months** churn far more often.

---

## Approach

1. Drop ID/leakage columns, encode categoricals.
2. Stratified train / validation / test split.
3. Compare three balancing regimes — original, **SMOTE oversampling**, **random undersampling**.
4. Train six ensembles (Decision Tree, Random Forest, Bagging, AdaBoost, Gradient Boosting) and tune the best with `RandomizedSearchCV` (scoring = recall).

![Model comparison](images/model_comparison.png)

---

## Results

The tuned **Gradient Boosting on undersampled data** reaches **~0.95 validation recall** on the attrition class while holding strong overall accuracy. The dominant predictors are transaction activity (`Total_Trans_Ct`, `Total_Trans_Amt`), revolving balance, and total relationship count.

**Recommendations:** incentivise transaction activity for low-usage cardholders, offer flexible terms to high-revolving-balance customers, and cross-sell products to deepen relationships.

---

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/credit_card_churn.ipynb
```

**Stack:** Python · scikit-learn · imbalanced-learn · pandas · seaborn
