
import pandas as pd
import os

file_path = "dataset/social_media_sentiment_dataset.csv"

if os.path.exists(file_path):

    print("Dataset found!")

    df = pd.read_csv(file_path)

    print("\nDataset loaded successfully!")

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nSentiment Distribution:")
    print(df["sentiment"].value_counts())

    os.makedirs("output", exist_ok=True)

    df.to_csv("output/loaded_dataset.csv", index=False)

    print("\nDataset saved successfully!")

else:
    print("Dataset not found!")
