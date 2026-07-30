"""
Project 5: Titanic Survival Prediction
Train script — data cleaning, feature engineering, model training, evaluation.
Run: python train_model.py
Produces: model.pkl (pipeline + metrics + feature list) used by app.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

RANDOM_STATE = 42

def extract_title(name):
    title = name.split(",")[1].split(".")[0].strip()
    mapping = {
        "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
        "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
        "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare",
        "Sir": "Rare", "Jonkheer": "Rare", "Dona": "Rare"
    }
    return mapping.get(title, title) if title not in ["Mr", "Mrs", "Miss", "Master"] else title


def load_and_clean():
    # Load the raw Kaggle-style Titanic dataset (columns match the classic train.csv)
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
    raw = pd.read_csv(url)

    df = pd.DataFrame()
    df["Pclass"] = raw["pclass"]
    df["Sex"] = raw["sex"]
    df["Age"] = raw["age"]
    df["SibSp"] = raw["sibsp"]
    df["Parch"] = raw["parch"]
    df["Fare"] = raw["fare"]
    df["Embarked"] = raw["embarked"]
    df["Survived"] = raw["survived"]
    # seaborn's copy doesn't include Name/Cabin/Ticket, so we synthesize a Title
    # proxy from 'who'/'adult_male'/'sex' since Name isn't available in this source.
    def synth_title(row):
        if row["who"] == "child":
            return "Master" if row["sex"] == "male" else "Miss"
        if row["sex"] == "male":
            return "Mr"
        return "Mrs" if row["parch"] > 0 or row["sibsp"] > 0 else "Miss"
    df["Title"] = raw.apply(synth_title, axis=1)
    df["has_cabin"] = raw["deck"].notna().astype(int)

    # --- Data Cleaning ---
    df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(lambda x: x.fillna(x.median()))
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # --- Feature Engineering ---
    df["family_size"] = df["SibSp"] + df["Parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)

    return df


def build_features(df):
    features = pd.get_dummies(
        df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
            "Title", "has_cabin", "family_size", "is_alone"]],
        columns=["Sex", "Embarked", "Title"],
        drop_first=True
    )
    return features


def main():
    df = load_and_clean()
    X = build_features(df)
    y = df["Survived"]
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "report": classification_report(y_test, preds),
    }

    coef_table = (
        pd.DataFrame({"feature": feature_columns, "coefficient": model.coef_[0]})
        .sort_values("coefficient", key=abs, ascending=False)
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "metrics": metrics,
            "coef_table": coef_table,
            "clean_df": df,  # kept for the EDA tab in the app
        },
        "model.pkl",
    )

    print("Model trained and saved to model.pkl")
    print(f"Accuracy:  {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall:    {metrics['recall']:.3f}")
    print(f"F1 score:  {metrics['f1']:.3f}")


if __name__ == "__main__":
    main()
