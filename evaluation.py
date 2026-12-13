
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("======================================")
print("       MODEL EVALUATION")
print("======================================")

# 1. Load sentiment analysis results
df = pd.read_csv("output/sentiment_results.csv")

print("\nDataset loaded successfully!")
print("Total Records:", len(df))

# 2. Extract actual and predicted sentiments
actual = df["sentiment"]
predicted = df["predicted_sentiment"]

labels = ["Positive", "Negative", "Neutral"]

# 3. Calculate evaluation metrics
accuracy = accuracy_score(actual, predicted)

precision = precision_score(
    actual, predicted,
    labels=labels,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    actual, predicted,
    labels=labels,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    actual, predicted,
    labels=labels,
    average="weighted",
    zero_division=0
)

# 4. Display evaluation results
print("\n========== PERFORMANCE METRICS ==========")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

# 5. Classification report
report = classification_report(
    actual,
    predicted,
    labels=labels,
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

# 6. Confusion matrix
cm = confusion_matrix(
    actual,
    predicted,
    labels=labels
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# 7. Create evaluation output folder
os.makedirs("output/evaluation", exist_ok=True)

# 8. Save performance metrics and report
with open(
    "output/evaluation/classification_report.txt",
    "w"
) as file:

    file.write("MODEL EVALUATION RESULTS\n")
    file.write("========================\n\n")

    file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Precision: {precision * 100:.2f}%\n")
    file.write(f"Recall: {recall * 100:.2f}%\n")
    file.write(f"F1 Score: {f1 * 100:.2f}%\n\n")

    file.write("CLASSIFICATION REPORT\n")
    file.write(report)

# 9. Plot confusion matrix
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("VADER Sentiment Analysis - Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.tight_layout()

plt.savefig(
    "output/evaluation/confusion_matrix.png",
    dpi=300
)

plt.show()

# 10. Save metrics separately
metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],
    "Score": [
        accuracy,
        precision,
        recall,
        f1
    ]
})

metrics.to_csv(
    "output/evaluation/performance_metrics.csv",
    index=False
)

print("\n======================================")
print(" EVALUATION COMPLETED SUCCESSFULLY!")
print("======================================")

print("\nFiles saved in output/evaluation/")
