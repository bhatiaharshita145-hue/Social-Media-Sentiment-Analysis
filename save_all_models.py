
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "output" / "cleaned_dataset.csv"
MODEL_DIR = BASE_DIR / "output" / "ml_models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

# Prepare data
df = df.dropna(subset=["cleaned_text", "sentiment"])
df["cleaned_text"] = df["cleaned_text"].astype(str)
df = df[df["cleaned_text"].str.strip() != ""]

X = df["cleaned_text"]
y = df["sentiment"].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Define all three models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    )
}

results = []

print("\nTraining models...")

for model_name, classifier in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words="english"
            )
        ),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    # Save each complete pipeline
    filename = model_name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        pipeline,
        MODEL_DIR / filename
    )

    print(f"{model_name} Accuracy: {accuracy * 100:.2f}%")
    print(f"Saved: {filename}")

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Accuracy Percentage": round(accuracy * 100, 2)
    })

# Save comparison results
comparison = pd.DataFrame(results)

comparison.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

print("\nAll three models saved successfully!")
