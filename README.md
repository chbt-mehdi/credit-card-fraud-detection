# Credit Card Fraud Detection

> Kaggle competition entry: detecting fraudulent card transactions in a dataset where only 0.18% of rows are fraud, using scikit-learn, XGBoost and PyCaret. Best submission: One-class SVM anomaly detector, public AUC 0.80974, private AUC 0.69378.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=white)

![ROC curve of the Quadratic Discriminant Analysis model](images/qda-roc-curve.png)

## Business Question

Card issuers need to recognise fraudulent transactions so that customers are not charged for purchases they did not make. This project is an entry to the Kaggle competition [Credit Card Fraud Prediction](https://www.kaggle.com/competitions/credit-card-fraud-prediction) (final problem of Recognizance'24, the ML event of Prastuti, IIT BHU). The task: predict, for each transaction in the test set, a score for `IsFraud`. Submissions are ranked by area under the ROC curve (AUC).

The practical question behind it: with so few fraud cases, does a supervised classifier or an unsupervised anomaly detector rank fraud better?

## Data

- **Source:** [Kaggle competition: Credit Card Fraud Prediction](https://www.kaggle.com/competitions/credit-card-fraud-prediction).
- **Size:** 219,129 transactions in total. `train.csv`: 150,000 rows x 32 columns (labelled). `test.csv`: 69,129 rows x 31 columns (no label).
- **Key fields:** `Time`, `feat1` to `feat28` (anonymised numeric features), `Transaction_Amount`, and the target `IsFraud` (0 or 1).
- **Quality:** no missing values and no duplicate rows in either file.
- **Class balance:** 99.82% legitimate, 0.18% fraud in the training set.
- **Not in this repo:** the raw data (about 34 MB zipped) is not included. Download `train.csv` and `test.csv` from the competition page, put them in a folder of your choice, and update the `pd.read_csv(...)` paths in the "Load dataset" cell of each notebook. `sample_submission.csv` is already in `submissions/`.

## Approach

1. **Exploration** (pandas, seaborn): data types, descriptive statistics, missing values, duplicates, correlation heatmap, distribution of each feature, class balance.
2. **Preparation:** stratified 75/25 train/test split of the labelled data (112,500 / 37,500 rows), then `StandardScaler`.
3. **Nine classifiers with scikit-learn and XGBoost** (`Eda_1part.ipynb`): Logistic Regression, Gaussian Naive Bayes, Support Vector Classifier, K-Nearest Neighbours, Quadratic Discriminant Analysis (QDA), Linear Discriminant Analysis, Decision Tree, Random Forest, XGBoost. Six of them (KNN, QDA, LDA, Decision Tree, Random Forest, XGBoost) go through `GridSearchCV` (4-fold, refit on ROC AUC); the notebook keeps only the retained parameter values in each grid so that it runs quickly.
4. **PyCaret classification** (`Eda_2part.ipynb`): `compare_models(sort='AUC')` with 10-fold stratified cross-validation as a second opinion on model choice.
5. **PyCaret anomaly detection** (`Eda_2part.ipynb`): the label is dropped and an Isolation Forest scores each transaction; the anomaly score is submitted as the fraud score.
6. **Kaggle submissions:** one from the QDA classifier, two from anomaly detectors (Isolation Forest and One-class SVM).

## Key Results

**Kaggle scores (AUC)**

| Rank | Model | File | Public score | Private score |
|------|-------|------|--------------|---------------|
| 1 | One-class SVM detector (anomaly detection) | `submissions/Submission_ad_svm.csv` | 0.80974 | 0.69378 |
| 2 | Isolation Forest (anomaly detection) | `submissions/Submission_ad.csv` | 0.80748 | 0.68337 |

**Classifiers on the 25% hold-out set (37,500 transactions, 67 fraud cases)**

| Model | Precision | Recall | F1 | Accuracy | AUC |
|-------|-----------|--------|----|----------|-----|
| Logistic Regression | 0.333333 | 0.014925 | 0.028571 | 0.998187 | 0.507436 |
| Gaussian Naive Bayes | 0.021936 | 0.432836 | 0.041757 | 0.964507 | 0.699147 |
| Support Vector Classifier | 0.000000 | 0.000000 | 0.000000 | 0.998213 | 0.500000 |
| K-Neighbors Classifier | 0.000000 | 0.000000 | 0.000000 | 0.998213 | 0.500000 |
| Quadratic Discriminant Analysis | 0.022371 | 0.447761 | 0.042614 | 0.964053 | 0.706369 |
| Linear Discriminant Analysis | 0.047847 | 0.149254 | 0.072464 | 0.993173 | 0.571969 |
| Decision Tree | 0.062500 | 0.014925 | 0.024096 | 0.997840 | 0.507262 |
| Random Forest | 0.000000 | 0.000000 | 0.000000 | 0.998213 | 0.500000 |
| XGBoost | 0.000000 | 0.000000 | 0.000000 | 0.998213 | 0.500000 |

In this table AUC is computed from the predicted class (0 or 1), not from predicted probabilities, so a model that never predicts fraud scores exactly 0.5.

- **Accuracy is misleading here.** Four models reach 99.82% accuracy by predicting "not fraud" for every transaction, and catch no fraud at all.
- **QDA was the best classifier** on the hold-out set: it found 30 of the 67 fraud cases (recall 0.45), at the cost of 1,311 false alarms.
- **PyCaret agreed.** In its 10-fold cross-validated comparison, QDA ranked first with AUC 0.7720, ahead of Logistic Regression (0.7620) and Linear Discriminant Analysis (0.7502).
- **Both scored Kaggle submissions come from anomaly detection.** The notebook chose to try this route because of the extreme class imbalance: the detectors learn what normal transactions look like instead of learning from very few fraud examples.
- The scores differ a lot between the public and the private leaderboard (about 0.81 vs 0.69). With this few fraud cases, a single score should be read with caution.

![Confusion matrix of the QDA model on PyCaret's hold-out set](images/qda-confusion-matrix.png)

![Distribution of the 28 anonymised features](images/feature-distributions.png)

## Repository Structure

```
credit-card-fraud-detection/
├── Eda_1part.ipynb              exploration + nine scikit-learn / XGBoost classifiers
├── Eda_2part.ipynb              PyCaret classification, PyCaret anomaly detection, submission files (19 MB, GitHub may not render it)
├── submissions/
│   ├── sample_submission.csv    submission template provided by the competition
│   ├── Submission_cm.csv        QDA classifier submission
│   ├── Submission_ad.csv        Isolation Forest submission
│   └── Submission_ad_svm.csv    One-class SVM submission (best score)
├── images/                      figures used in this README
└── README.md
```

## How to Run

1. Install Python (the notebooks were run with Python 3.11) and the libraries: `pip install pandas numpy matplotlib seaborn plotly scipy statsmodels scikit-learn xgboost pycaret ydata-profiling jupyter`.
2. Download `train.csv` and `test.csv` from the [competition page](https://www.kaggle.com/competitions/credit-card-fraud-prediction).
3. Open `Eda_1part.ipynb`. In the "Load dataset" cell, replace the `D:/all/Data/...` paths with the location of your files (`sample_submission.csv` is in `submissions/`). Run all cells.
4. Do the same in `Eda_2part.ipynb`. Its last cell writes `Submission_ad.csv` and `Submission_cm.csv` to the working directory.

`Eda_2part.ipynb` is large because it stores the output of an interactive Plotly chart (t-SNE plot of the Isolation Forest). If GitHub does not render it, download it and open it locally. The first part is also on Kaggle: [credit-card-fraud-detection-part1](https://www.kaggle.com/code/mehdichaibat/credit-card-fraud-detection-part1).

Note: the saved notebook contains the code for the Isolation Forest submission only. The code that produced `Submission_ad_svm.csv` (One-class SVM) is not in the saved notebook.

## Author

**Mehdi Chaibat** — Data Analyst

[Portfolio](https://c-mehdi.netlify.app/) · [LinkedIn](https://www.linkedin.com/in/chaibat-mehdi-data-analyst/) · [GitHub](https://github.com/chbt-mehdi)
