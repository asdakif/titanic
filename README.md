# Titanic - Machine Learning

A machine learning project for the Kaggle Titanic competition. Three models are compared and the best-performing one is selected. Predictions are written to `titanic_submission.csv`.

## Pushing to GitHub

1. Create a new repo on [GitHub](https://github.com/new) (e.g. `titanic`)
2. Add the remote and push:

```bash
git remote add origin https://github.com/asdakif/titanic.git
git branch -M main
git push -u origin main
```

## Project Structure

```
titanic/
├── datasets/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── titanic.py
├── titanic_submission.csv
├── requirements.txt
└── README.md
```

> **Note:** Download the datasets from [Kaggle Titanic](https://www.kaggle.com/c/titanic/data) and place them in the `datasets/` folder.

## Installation

```bash
git clone https://github.com/asdakif/titanic.git
cd titanic

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
python titanic.py
```

## Sample Output

When the script runs, three models are trained and evaluated on the validation set:

| Model               | Accuracy |
|---------------------|----------|
| Logistic Regression | 0.8436   |
| Random Forest       | 0.8101   |
| Gradient Boosting   | 0.8268   |

**Best model:** Logistic Regression (84.36% accuracy)

### Logistic Regression Details

```
              precision    recall  f1-score   support

           0       0.85      0.90      0.88       110
           1       0.83      0.75      0.79        69

    accuracy                           0.84       179
   macro avg       0.84      0.83      0.83       179
weighted avg       0.84      0.84      0.84       179

[[99 11]
 [17 52]]
```

`titanic_submission.csv` is created when the script finishes.

## Feature Engineering

- **FamilySize:** SibSp + Parch + 1
- **IsAlone:** Whether the passenger was traveling alone
- **Title:** Title extracted from name (Mr, Mrs, Miss, Rare, etc.)

## Models

- Logistic Regression
- Random Forest (100 trees)
- Gradient Boosting

The model with the highest accuracy is automatically selected to generate test set predictions.
