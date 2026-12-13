
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os

# Load cleaned dataset
df = pd.read_csv("output/cleaned_dataset.csv")

# Create output folder
os.makedirs("output/graphs", exist_ok=True)

sns.set_theme(style="whitegrid")

print("========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Dataset overview
print("\nDataset Shape:")
print(df.shape)

print("\nSentiment Counts:")
print(df["sentiment"].value_counts())

# 2. Sentiment distribution bar chart
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="sentiment",
    hue="sentiment",
    order=["Positive", "Negative", "Neutral"],
    palette="Set2",
    legend=False
)

plt.title("Social Media Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Posts")
plt.tight_layout()

plt.savefig("output/graphs/sentiment_distribution.png")
plt.show()

# 3. Sentiment percentage
sentiment_percent = (
    df["sentiment"].value_counts(normalize=True) * 100
)

print("\nSentiment Percentage:")
print(sentiment_percent.round(2))

# 4. Platform-wise sentiment analysis
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="platform",
    hue="sentiment",
    palette="Set2"
)

plt.title("Platform-wise Sentiment Analysis")
plt.xlabel("Social Media Platform")
plt.ylabel("Number of Posts")
plt.tight_layout()

plt.savefig("output/graphs/platform_sentiment.png")
plt.show()

# 5. Topic-wise sentiment analysis
plt.figure(figsize=(11, 6))

sns.countplot(
    data=df,
    y="topic",
    hue="sentiment",
    palette="Set2"
)

plt.title("Topic-wise Sentiment Analysis")
plt.xlabel("Number of Posts")
plt.ylabel("Topic")
plt.tight_layout()

plt.savefig("output/graphs/topic_sentiment.png")
plt.show()

# 6. Word cloud
text_data = " ".join(
    df["cleaned_text"].dropna().astype(str)
)

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white",
    max_words=100
).generate(text_data)

plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Social Media Word Cloud")
plt.tight_layout()

plt.savefig("output/graphs/wordcloud.png")
plt.show()

print("\nAll EDA charts generated successfully!")
print("Check the output/graphs folder.")
