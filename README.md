
# Predicting Peer-to-Peer Loan Default at Origination: Leakage-Safe Preprocessing of Bondora Data

**Machine Learning – Assignment 1**  
*Problem, Dataset and Preprocessing (Part 1)*

## Group Members

| Name | Roll No. | Contribution |
|---|---|---|
| Amina binte Sarmad | f2024376269 | Dataset inspection, EDA, research questions, preprocessing pipeline, feature engineering, report writing |

## Project Summary

This project predicts whether a peer-to-peer loan will default, using only information available when the loan is offered. The aim is to help investors judge credit risk before funding a loan.

This assignment covers the problem definition, literature review, research questions, dataset documentation, exploratory data analysis (EDA), and a leakage-safe preprocessing pipeline. Model building and evaluation will be covered in Assignment 2.

### Research Questions

1. **RQ1:** When using logistic regression, does complete-case deletion produce a higher default-class F1 score than median/mode imputation?
2. **RQ2:** How do AUC and default-class recall change when only features available at origination are used instead of all columns?
3. **RQ3:** Does applying SMOTE to the training data improve recall for defaulted loans compared with the original training data?

## Dataset

- **Name:** Bondora P2P Loans
- **Author:** Marco Beyer (Kaggle)
- **Source:** Estonian lending platform Bondora
- **Link:** [Bondora P2P Loans Dataset](https://www.kaggle.com/datasets/marcobeyer/bondora-p2p-loans)
- **Licence:** CC0
- **Size:** 409,951 rows and 97 columns (approximately 219 MB)
- **Period:** 28 February 2009 to 22 August 2024
- **Target:** `default = 1` if `DefaultDate` is present; otherwise `0`.

The raw dataset is not included in this repository because of its size. Download `LoanData.csv` from the Kaggle link above and place it inside a folder named `data/`, so the file path is:

```text
data/LoanData.csv
```

## Repository Contents

| File | Description |
|---|---|
| `notebook.ipynb` | Full analysis covering dataset documentation, EDA, preprocessing, and baseline. |
| `train_processed.csv` | Processed training set (96,061 rows, 111 predictors + target). |
| `test_processed.csv` | Processed test set (24,016 rows, 111 predictors + target). |
| `data_dictionary.csv` | Data dictionary for the 97 original columns. |
| `leaky_columns_removed.csv` | List of removed post-origination, bidding, and Bondora risk-output columns. |
| `fig_*.png` | Figures produced by the notebook, including missing values, histograms, boxplots, correlation, target distribution, and pipeline. |
| `README.md` | Project documentation and instructions. |

The report PDF (`A1_GroupNo_Title.pdf`) is submitted separately.

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/AminaBinteSarmad12/bondora-default-prediction.git
cd bondora-default-prediction
```

### 2. Install the Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
```

### 3. Download the Dataset

Download `LoanData.csv` from [Kaggle](https://www.kaggle.com/datasets/marcobeyer/bondora-p2p-loans) and save it inside the `data/` folder:

```text
data/LoanData.csv
```

### 4. Run the Notebook

```bash
jupyter notebook notebook.ipynb
```

Use **Kernel → Restart & Run All** to execute the notebook from beginning to end.

The notebook generates the figures and saves the processed training and test datasets in the working folder.

## Environment

- **Python:** 3.14.5
- **Libraries:**
  - pandas
  - numpy
  - scikit-learn
  - matplotlib
  - Jupyter Notebook

Scikit-learn components used include `train_test_split`, `OneHotEncoder`, `StandardScaler`, `accuracy_score`, and `recall_score`.

## Preprocessing Overview

1. **Data cleaning:** Removed identifiers and underage records and corrected data types.
2. **Target definition:** Kept completed loans (repaid or defaulted) issued through 2019, leaving 120,077 loans.
3. **Leakage prevention:** Removed post-origination fields, bidding fields, and Bondora risk outputs.
4. **Train/test split:** Applied a stratified 80/20 split using `random_state = 42`.
5. **Missing values:** Used median/mode imputation with missingness indicators, fitted on training data only.
6. **Outlier handling:** Capped `IncomeTotal` and `LiabilitiesTotal` at the training-set 99.9th percentile.
7. **Feature engineering:** Created loan-to-income, debt-to-income, and payment-to-income ratios and applied one-hot encoding.
8. **Feature selection:** Removed redundant features, leaving 111 predictors.
9. **Scaling:** Standardised continuous features using parameters fitted on the training data only.

**Leakage prevention:** Every preprocessing step that learns from data was fitted on the training set and then applied unchanged to the test set.

### Baseline (Majority Class)

- **Accuracy:** 0.609
- **Default recall:** 1.0

## Ethics Note

The dataset contains borrower information such as age, gender, and country. Most records come from Finland and Estonia, so the results may not generalise equally well to other countries. Incorrect predictions could also result in creditworthy borrowers being rejected.

## References

See the report PDF for the complete IEEE-style reference list.
