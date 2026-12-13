
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("=" * 55)
print("       MACHINE LEARNING MODEL COMPARISON")
print("=" * 55)

# 1. Load cleaned dataset
df = pd.read_csv("output/cleaned_dataset.csv")

# 2. Prepare text and sentiment labels
df = df.dropna(subset=["sentiment"]).copy()
df["cleaned_text"] = df["cleaned_text"].fillna("").astype(str)
df = df[df["cleaned_text"].str.strip() != ""]

X = df["cleaned_text"]
y = df["sentiment"].astype(str)

print("\nDataset loaded successfully!")
print("Total records:", len(df))

print("\nSentiment distribution:")
print(y.value_counts())

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Naive Bayes": MultinomialNB(),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

# 5. Create output folders
os.makedirs("output/ml_models", exist_ok=True)
os.makedirs("output/graphs", exist_ok=True)

results = []

best_model_name = None
best_model = None
best_accuracy = -1
best_predictions = None

# 6. Train and evaluate models
for name, classifier in models.items():

    print("\n" + "=" * 45)
    print("Training:", name)
    print("=" * 45)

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

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test data
    predictions = pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1 Score : {f1 * 100:.2f}%")

    # Select best model based on accuracy
    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model_name = name
        best_model = pipeline
        best_predictions = predictions

# 7. Create comparison dataframe
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# 8. Save comparison results
results_df.to_csv(
    "output/ml_models/model_comparison.csv",
    index=False
)

# 9. Save best trained model
joblib.dump(
    best_model,
    "output/ml_models/best_sentiment_model.pkl"
)

print("\nBest Model:", best_model_name)

# 10. Generate classification report
report = classification_report(
    y_test,
    best_predictions,
    zero_division=0
)

with open(
    "output/ml_models/best_model_report.txt",
    "w"
) as file:

    file.write("BEST MODEL: " + best_model_name + "\n\n")
    file.write(report)

print("\nBest Model Classification Report:")
print(report)

# 11. Generate confusion matrix
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=labels
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Best Machine Learning Model - Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.tight_layout()

plt.savefig(
    "output/ml_models/best_model_confusion_matrix.png",
    dpi=300
)

plt.close()

# 12. Generate model comparison graph
plot_data = results_df.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=plot_data,
    x="Model",
    y="Score",
    hue="Metric",
    palette="Purples"
)

plt.title("Machine Learning Model Performance Comparison")
plt.ylabel("Performance Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    "output/ml_models/model_comparison.png",
    dpi=300
)

plt.close()

# 13. Completion message
print("\n" + "=" * 55)
print(" MACHINE LEARNING TRAINING COMPLETED!")
print("=" * 55)

print("\nSaved files:")
print("1. model_comparison.csv")
print("2. best_model_report.txt")
print("3. best_model_confusion_matrix.png")
print("4. model_comparison.png")
print("5. best_sentiment_model.pkl")

print("\nBest Model:", best_model_name)
print("Best Accuracy:", round(best_accuracy * 100, 2), "%")
