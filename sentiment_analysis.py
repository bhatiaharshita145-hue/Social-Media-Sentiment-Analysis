
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize VADER
analyzer = SentimentIntensityAnalyzer()


# Function to classify sentiment
def analyze_sentiment(text):

    scores = analyzer.polarity_scores(str(text))

    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"

    elif compound <= -0.05:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    return pd.Series([
        scores["pos"],
        scores["neg"],
        scores["neu"],
        compound,
        sentiment
    ])


# Main function
def perform_sentiment_analysis():

    print("Loading cleaned dataset...")

    df = pd.read_csv("output/cleaned_dataset.csv")

    print("\nDataset loaded successfully!")

    print("\nPerforming Sentiment Analysis...")

    # Apply VADER to cleaned text
    df[
        ["positive_score", "negative_score",
         "neutral_score", "compound_score",
         "predicted_sentiment"]
    ] = df["cleaned_text"].apply(analyze_sentiment)

    print("\nSentiment Analysis Completed!")

    # Display sentiment distribution
    print("\nPredicted Sentiment Distribution:")

    print(df["predicted_sentiment"].value_counts())

    # Compare original and predicted sentiment
    print("\nActual vs Predicted Sentiment:")

    comparison = pd.crosstab(
        df["sentiment"],
        df["predicted_sentiment"]
    )

    print(comparison)

    # Calculate agreement with existing labels
    accuracy = (
        df["sentiment"] == df["predicted_sentiment"]
    ).mean() * 100

    print("\nAgreement with Dataset Labels:")
    print(f"{accuracy:.2f}%")

    # Save results
    os.makedirs("output", exist_ok=True)

    df.to_csv(
        "output/sentiment_results.csv",
        index=False
    )

    # Plot sentiment distribution
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="predicted_sentiment",
        hue="predicted_sentiment",
        order=["Positive", "Negative", "Neutral"],
        palette="Set2",
        legend=False
    )

    plt.title("VADER Sentiment Analysis Results")
    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Number of Posts")

    plt.tight_layout()

    os.makedirs("output/graphs", exist_ok=True)

    plt.savefig(
        "output/graphs/vader_sentiment.png"
    )

    plt.show()

    print("\nResults saved successfully!")
    print("File: output/sentiment_results.csv")


if __name__ == "__main__":

    perform_sentiment_analysis()
