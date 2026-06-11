# Who Wants to Leave? Predicting Emigration Intent Across the MENA Region Using Machine Learning

A machine learning pipeline predicting emigration intent across MENA countries using Arab Barometer Wave VII survey data — featuring logistic regression, random forest, gradient boosting, and K-means clustering for regional profiling.

---

## Overview

Every year, thousands of people across the Middle East and North Africa quietly weigh whether life elsewhere might be better than life at home. This project treats that calculation as a prediction problem.

Using data from the **Arab Barometer Wave VII**: a nationally representative survey of over 26,000 respondents across 12 MENA countries. We build classification models to predict individual-level emigration intent, then apply unsupervised learning to profile the distinct motivational subgroups hidden inside the aggregate statistic.

The central finding: **29.8% of respondents expressed emigration intent**, but this figure conceals three fundamentally different populations — aspirational youth, distressed households, and mobile professionals; each driven by different forces and requiring different responses.

---

## Research Questions

1. Can individual and country-level survey features reliably predict who intends to emigrate?
2. Among those who want to leave, are they a monolithic group — or do meaningfully different motivational profiles exist?

---

## Data

**Source:** [Arab Barometer Wave VII (2021–2022)](https://www.arabbarometer.org/survey-data/data-downloads/)

The dataset must be downloaded directly from Arab Barometer, as it requires registration. Once downloaded, place the file in the `data/raw/` directory.

> The raw data file is excluded from this repository via `.gitignore` in accordance with Arab Barometer's data use terms.

**Coverage:** 26,154 respondents across Algeria, Egypt, Iraq, Jordan, Kuwait, Lebanon, Libya, Mauritania, Morocco, Palestine, Sudan, and Tunisia.

**Target variable:** Q104 — *"Have you ever thought about emigrating from your country?"* (Binary: Yes/No)

### Preprocessing Summary

- Survey non-responses (codes 98/99) recoded to `NA`; age refusals (99999) handled separately
- Variables with structural missingness at the country level dropped (e.g., governance trust variables absent for Algeria, Egypt, and Kuwait)
- Imputation using country-level medians (ordinal/continuous) and modes (categorical)
- Multicollinearity check at 0.7 threshold; correlated variables removed
- Final dataset: **21 variables** across 5 thematic groups

---

## Methodology

### Phase 1 — Classification

Three models were built and compared:

| Model | Role |
|---|---|
| **Logistic Regression (lm14)** | Interpretable baseline; predictors selected via AIC across 13 sequential specifications |
| **Random Forest** | Variable importance screening; benchmark model |
| **Gradient Boosting** | Final predictive model; handles interaction effects and threshold behaviour |

- 80/20 train-test split with stratification to preserve class imbalance
- Class weights applied inversely to frequency to penalise misclassification of emigrants
- Evaluation metrics: **AUC** and **F1** (accuracy excluded due to class imbalance inflation)

### Phase 2 — Unsupervised Learning

Applied to the **7,772 respondents who expressed emigration intent**:

- **PCA** on numeric predictors to explore latent structure (first two components explain 29.1% of variance jointly)
- **K-means clustering** (k=3, selected via elbow method) on scaled original variables to produce interpretable cluster profiles

---

## Results

### Classification Performance (Test Set)

| Metric | Logistic Regression | Random Forest | Gradient Boosting |
|---|---|---|---|
| Accuracy | 0.6886 | **0.7567** | 0.6947 |
| AUC | 0.7576 | **0.7852** | 0.7684 |
| Precision | 0.4845 | **0.6711** | 0.4914 |
| Recall | **0.7040** | 0.3597 | 0.6950 |
| F1 Score | 0.5742 | 0.4684 | **0.5757** |

**Selected model: Gradient Boosting** — best practical balance of recall and precision for identifying at-risk populations.

### Top Predictors (Gradient Boosting — Relative Influence)

| Variable | Relative Influence (%) |
|---|---|
| country | 29.99 |
| age | 13.36 |
| employment_status | 9.67 |
| relationship_status | 8.67 |
| economic_pessimism | 5.74 |

Country alone accounts for nearly 30% of predictive influence which nearly double the next strongest predictor thus pointing to the primacy of structural context over individual attitudes.

### Cluster Profiles (k=3, emigrants only)

| | Cluster 1 | Cluster 2 | Cluster 3 |
|---|---|---|---|
| Mean Age | 24 | 42 | 36 |
| Gender | Male (63.6%) | Female (54.7%) | Male (66.5%) |
| Employment | Student (42.3%) | Housewife (41.6%) | Employed (54.5%) |
| Relationship | Single (88.5%) | Married (84.5%) | Married (56.7%) |
| Bank Account | No (81.2%) | No (86.7%) | Yes (88.0%) |
| Dominant Country | Sudan | Tunisia | Sudan |
| Profile | **Aspirational** — escape from stagnation | **Distress-driven** — material hardship | **Strategic** — classic brain drain |

