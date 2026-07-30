# 🚢 Titanic Survival Prediction (Project 5) — Streamlit App

A logistic regression classifier that predicts Titanic passenger survival,
wrapped in an interactive Streamlit app with three pages: **Predict**,
**Model Performance**, and **Explore the Data**.

## Files
- `train_model.py` — downloads the dataset, cleans it, engineers features
  (Title, family_size, is_alone, has_cabin), trains a `LogisticRegression`
  model, evaluates it, and saves everything to `model.pkl`.
- `app.py` — the Streamlit app. Loads `model.pkl` and lets you enter a
  passenger's details to get a live survival prediction, view model metrics
  (accuracy/precision/recall/F1, confusion matrix, top coefficients), and
  explore EDA charts.
- `model.pkl` — pre-trained model bundle (already included, so the app runs
  immediately).
- `requirements.txt` — Python dependencies.

## Run it locally
```bash
pip install -r requirements.txt

# (optional) retrain the model from scratch — overwrites model.pkl
python train_model.py

# launch the app
streamlit run app.py
```
Then open the URL Streamlit prints (usually http://localhost:8501).

## Deploy it for free — Streamlit Community Cloud
1. Push this folder to a public GitHub repo (see Section 5 of your handbook
   for the GitHub steps: `AIML-Project-RollNo-XXXXX`, with `app.py`,
   `train_model.py`, `model.pkl`, and `requirements.txt` at the root or in
   a clearly named subfolder).
2. Go to **share.streamlit.io**, sign in with GitHub, click **New app**.
3. Pick your repo/branch, set the main file path to `app.py`, and click **Deploy**.
4. Streamlit Cloud installs `requirements.txt` automatically and gives you a
   public URL like `https://<your-app>.streamlit.app` — that's your live demo
   link, great to add to the README/portfolio.

## Model summary
- Model: Logistic Regression
- Accuracy ≈ 0.83, Precision ≈ 0.80, Recall ≈ 0.74, F1 ≈ 0.77 (on a 20% held-out test set)
- Strongest predictors: Sex, Passenger Class, Title, and Fare — consistent
  with the historical "women and children first" pattern.
