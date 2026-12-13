
import pandas as pd
import re
import os

# ==========================================
# SOCIAL MEDIA DATA PREPROCESSING
# Optimised for 200,000 records
# ==========================================

INPUT_FILE = "dataset/social_media_sentiment_dataset.csv"
OUTPUT_FILE = "output/cleaned_dataset.csv"


def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove user mentions
    text = re.sub(r"@\w+", "", text)

    # Remove hashtag symbol but preserve the word
    text = re.sub(r"#", "", text)

    # Remove unnecessary special characters
    text = re.sub(r"[^a-zA-Z0-9\s']", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_data(df):

    print("\n========== DATA EXPLORATION ==========")

    print("\nOriginal Dataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    # Work on a copy
    df = df.copy()

    # Remove exact duplicate records
    df.drop_duplicates(inplace=True)

    # Remove records without sentiment labels
    df.dropna(subset=["sentiment"], inplace=True)

    # Handle missing text
    df["text"] = df["text"].fillna("")

    # Remove records with empty text
    df = df[df["text"].str.strip() != ""].copy()

    # Clean text using vectorised Pandas operations
    df["cleaned_text"] = (
        df["text"]
        .astype(str)
        .str.lower()
        .str.replace(r"http\S+|www\S+", "", regex=True)
        .str.replace(r"@\w+", "", regex=True)
        .str.replace("#", "", regex=False)
        .str.replace(r"[^a-zA-Z0-9\s']", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Remove records with empty cleaned text
    df = df[df["cleaned_text"] != ""].copy()

    print("\n========== CLEANING RESULTS ==========")

    print("\nCleaned Dataset Shape:")
    print(df.shape)

    print("\nRemaining Missing Values:")
    print(df.isnull().sum())

    print("\nPlatform Distribution:")
    print(df["platform"].value_counts())

    print("\nSentiment Distribution:")
    print(df["sentiment"].value_counts())

    return df


def main():

    print("\nLoading 200,000-record dataset...")

    if not os.path.exists(INPUT_FILE):
        print("Dataset not found:", INPUT_FILE)
        return

    df = pd.read_csv(INPUT_FILE)

    print("\nDataset loaded successfully!")

    cleaned_df = preprocess_data(df)

    os.makedirs("output", exist_ok=True)

    cleaned_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n===================================")
    print("PREPROCESSING COMPLETED")
    print("===================================")

    print("Original records:", len(df))
    print("Processed records:", len(cleaned_df))
    print("Saved file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
