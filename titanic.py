import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# 1) Data Loading
train_df = pd.read_csv("datasets/train.csv")
test_df = pd.read_csv("datasets/test.csv")

# 2) Feature Engineering
def add_features(df):
    df = df.copy()

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

    title_counts = df["Title"].value_counts()
    rare_titles = title_counts[title_counts < 10].index
    df["Title"] = df["Title"].replace(rare_titles, "Rare")

    df["Title"] = df["Title"].replace(["Mlle", "Ms"], "Miss")
    df["Title"] = df["Title"].replace("Mme", "Mrs")

    return df

train_df = add_features(train_df)
test_df = add_features(test_df)

# 3) Drop unnecessary columns
drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]

test_passenger_ids = test_df["PassengerId"]

train_df = train_df.drop(columns=drop_cols)
test_df = test_df.drop(columns=drop_cols)

# 4) X and y
X = train_df.drop("Survived", axis=1)
y = train_df["Survived"]

# 5) Categorical and numerical features
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# 6) Preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# 7) Validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8) Model pipelines
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

pipelines = {
    name: Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    for name, model in models.items()
}

# 9) Model training and evaluation
best_model_name = None
best_score = -1

for name, pipeline in pipelines.items():
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)

    score = accuracy_score(y_val, y_pred)

    print(f"\n{name} Accuracy: {score:.4f}")
    print(classification_report(y_val, y_pred))
    print(confusion_matrix(y_val, y_pred))

    if score > best_score:
        best_score = score
        best_model_name = name

print(f"\nBest model: {best_model_name} with accuracy {best_score:.4f}")

# 10) Final model selection and prediction
final_model = pipelines[best_model_name]
final_model.fit(X, y)

test_predictions = final_model.predict(test_df)

submission_df = pd.DataFrame({
    "PassengerId": test_passenger_ids,
    "Survived": test_predictions
})

submission_df.to_csv("titanic_submission.csv", index=False)
print("titanic_submission.csv created successfully.")