"""
Project 5: Titanic Survival Prediction — Streamlit App
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="wide")

# ---------------------------------------------------------
# Load trained model + artifacts
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    return joblib.load("model.pkl")

artifacts = load_artifacts()
model = artifacts["model"]
feature_columns = artifacts["feature_columns"]
metrics = artifacts["metrics"]
coef_table = artifacts["coef_table"]
df = artifacts["clean_df"]

# ---------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------
st.sidebar.title("🚢 Titanic Survival Prediction")
page = st.sidebar.radio("Go to", ["Predict", "Model Performance", "Explore the Data"])

# ===========================================================
# PAGE 1: Predict
# ===========================================================
if page == "Predict":
    st.title("🚢 Titanic Survival Predictor")
    st.write(
        "Enter a passenger's details below and the logistic regression model "
        "will estimate their chance of survival."
    )

    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2,
                               format_func=lambda x: f"Class {x}")
        sex = st.radio("Sex", ["male", "female"], horizontal=True)
        age = st.slider("Age", 0, 80, 29)
        title = st.selectbox("Title", ["Mr", "Mrs", "Miss", "Master", "Rare"])

    with col2:
        sibsp = st.number_input("Siblings / Spouses aboard", 0, 8, 0)
        parch = st.number_input("Parents / Children aboard", 0, 6, 0)
        fare = st.slider("Fare paid ($)", 0.0, 512.0, 32.0)
        embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"],
                                 format_func=lambda x: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[x])
        has_cabin = st.checkbox("Had a recorded cabin", value=False)

    family_size = sibsp + parch + 1
    is_alone = 1 if family_size == 1 else 0

    if st.button("Predict Survival", type="primary"):
        input_dict = {
            "Pclass": pclass,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "has_cabin": int(has_cabin),
            "family_size": family_size,
            "is_alone": is_alone,
            "Sex": sex,
            "Embarked": embarked,
            "Title": title,
        }
        input_df = pd.DataFrame([input_dict])
        input_encoded = pd.get_dummies(input_df, columns=["Sex", "Embarked", "Title"])

        # Align columns with training feature set
        for col in feature_columns:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        input_encoded = input_encoded[feature_columns]

        proba = model.predict_proba(input_encoded)[0][1]
        prediction = model.predict(input_encoded)[0]

        st.divider()
        c1, c2 = st.columns([1, 2])
        with c1:
            if prediction == 1:
                st.success(f"### ✅ Survives\n**Probability: {proba:.1%}**")
            else:
                st.error(f"### ❌ Does Not Survive\n**Probability of survival: {proba:.1%}**")
        with c2:
            st.progress(float(proba))
            st.caption(
                f"Family size: {family_size} · "
                f"{'Traveling alone' if is_alone else 'Traveling with family'}"
            )

# ===========================================================
# PAGE 2: Model Performance
# ===========================================================
elif page == "Model Performance":
    st.title("📊 Model Performance")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    c2.metric("Precision", f"{metrics['precision']:.1%}")
    c3.metric("Recall", f"{metrics['recall']:.1%}")
    c4.metric("F1 Score", f"{metrics['f1']:.1%}")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Confusion Matrix")
        cm = np.array(metrics["confusion_matrix"])
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Did not survive", "Survived"],
                    yticklabels=["Did not survive", "Survived"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with col2:
        st.subheader("Top Feature Coefficients")
        top = coef_table.head(10)
        fig2, ax2 = plt.subplots()
        colors = ["#2ca02c" if v > 0 else "#d62728" for v in top["coefficient"]]
        ax2.barh(top["feature"][::-1], top["coefficient"][::-1],
                 color=colors[::-1])
        ax2.set_xlabel("Coefficient (impact on survival log-odds)")
        st.pyplot(fig2)

    st.caption(
        "Positive coefficients increase predicted odds of survival; "
        "negative coefficients decrease it."
    )

# ===========================================================
# PAGE 3: Explore the Data
# ===========================================================
else:
    st.title("🔍 Explore the Titanic Dataset")
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Survival Rate by Sex")
        fig, ax = plt.subplots()
        sns.barplot(data=df, x="Sex", y="Survived", ax=ax)
        ax.set_ylabel("Survival rate")
        st.pyplot(fig)

    with col2:
        st.subheader("Survival Rate by Class")
        fig, ax = plt.subplots()
        sns.barplot(data=df, x="Pclass", y="Survived", ax=ax)
        ax.set_ylabel("Survival rate")
        st.pyplot(fig)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Age Distribution by Survival")
        fig, ax = plt.subplots()
        sns.histplot(data=df, x="Age", hue="Survived", kde=True, bins=30, ax=ax)
        st.pyplot(fig)

    with col4:
        st.subheader("Correlation Heatmap")
        numeric_df = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare",
                          "family_size", "is_alone", "has_cabin"]]
        fig, ax = plt.subplots()
        sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        st.pyplot(fig)
