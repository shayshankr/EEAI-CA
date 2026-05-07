# EEAI-CA — Engineering and Evaluating Artificial Intelligence (Continuous Assessment)

**Module:** Engineering and Evaluating Artificial Intelligence  
**Institution:** National College of Ireland  

**Contributors:**
- [Shayshank Rathore](https://github.com/shayshankr)
- [Mohammad Shehnaj](https://github.com/Mohammad-Shehnaj)

---

## Overview

This project implements and evaluates **chained multi-output classification** on customer-support ticket data from Huawei's AppGallery and Purchasing support channels. The goal is to hierarchically predict a ticket's support category across three levels: Type 2 → Type 3 → Type 4.

Two classification algorithms are benchmarked:
- **Random Forest** (ensemble, non-linear)
- **Logistic Regression** (linear baseline)

---

## Tasks

### Task 1 — Chained Multi-Output Classification

Three models are trained independently, one per output label (Type 2, Type 3, Type 4).  
Prediction proceeds in a chain:

```
Type 2 → Type 3 (evaluated only if Type 2 is correct)
        → Type 4 (evaluated only if Type 2 and Type 3 are both correct)
```

**Chained accuracy** scores each test sample based on how far through the chain it is predicted correctly:

| Outcome | Score |
|---------|-------|
| All three correct | 1.00 |
| Type 2 + Type 3 correct, Type 4 wrong | 0.67 |
| Type 2 correct only | 0.33 |
| Type 2 wrong | 0.00 |

The final reported accuracy is the mean score across **all** test samples.

### Task 2 — Hierarchical Classification

Prediction is done step-by-step using filtered data at each stage:

- Model 1 (Type 2) predicts on full data
- Model 2 (Type 3) is trained only on samples where Model 1 was correct
- Model 3 (Type 4) is trained only on samples where Models 1 and 2 were both correct

Each model is fully modular and independently selectable at runtime.

---

## Repository Structure

```
EEAI-CA/
├── data/
│   ├── AppGallery.csv          # Huawei AppGallery support tickets
│   └── Purchasing.csv          # Huawei Purchasing support tickets
├── traning_model/
│   ├── model_interface.py      # Abstract base class (fit / predict / evaluate)
│   ├── random_forest_model.py  # RandomForestChained implementation
│   └── logistic_regression_model.py  # LogisticRegressionChained implementation
├── tests/
│   └── test_pipeline.py        # Unit tests for models and preprocessing
├── data_preprocessing.py       # Data loading, cleaning, TF-IDF, label encoding, train/test split
├── main.py                     # MLController — runs all 4 model × dataset combinations
├── requirements.txt            # Python dependencies
└── .github/workflows/
    └── python-package-conda.yml  # CI pipeline (lint + test)
```

---

## How to Run

### 1. Clone and install

```bash
git clone https://github.com/shayshankr/EEAI-CA.git
cd EEAI-CA
pip install -r requirements.txt
```

### 2. Run all models

```bash
python main.py
```

This runs all four combinations (Random Forest / Logistic Regression × AppGallery / Purchasing) and prints:
- A combined classification report (Type 2 + Type 3 + Type 4)
- Final chained accuracy for each combination

### 3. Run tests

```bash
pytest tests/ -v
```

---

## Data Preprocessing

`data_preprocessing.py` performs the following steps:

1. Load CSV and strip column name whitespace
2. Drop non-informative columns (`Ticket id`, `Interaction id`, `Interaction date`, `Mailbox`, `Innso TYPOLOGY_TICKET`)
3. Fill missing values with `"Unknown"`
4. Label-encode `Type 1`, `Type 2`, `Type 3`, `Type 4`
5. TF-IDF vectorise `Ticket Summary` and `Interaction content` (max 100 features each)
6. Split into 80% train / 20% test (`random_state=42`)

---

## Results

| Model | Dataset | Chained Accuracy |
|-------|---------|-----------------|
| Random Forest | AppGallery | ~62% |
| Logistic Regression | AppGallery | ~67% |
| Random Forest | Purchasing | ~76% |
| Logistic Regression | Purchasing | ~80% |

Accuracy is lower than per-stage accuracy because all three stages must be correct for a sample to score 1.0.

---

## Dependencies

```
numpy
pandas
scikit-learn
scipy
```

Full pinned versions are in `requirements.txt`.

---

## CI

GitHub Actions runs on every push and pull request:
1. Install dependencies via pip
2. Lint with flake8 (syntax errors and undefined names)
3. Run pytest test suite
