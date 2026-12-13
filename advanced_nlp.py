
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer

print("=" * 55)
print("       ADVANCED NLP - WORD CLOUD & KEYWORD ANALYSIS")
print("=" * 55)

# 1. Load cleaned dataset
df = pd.read_csv("output/cleaned_dataset.csv")

df = df.dropna(subset=["cleaned_text"]).copy()
df["cleaned_text"] = df["cleaned_text"].astype(str)

print("\nDataset loaded successfully!")
print("Total posts:", len(df))

# 2. Create output folders
os.makedirs("output/advanced_nlp", exist_ok=True)
os.makedirs("output/graphs", exist_ok=True)

# 3. Define stop words
stop_words = {
    "the", "is", "are", "was", "were", "a", "an", "and",
    "or", "but", "to", "of", "in", "on", "for", "with",
    "this", "that", "it", "i", "my", "me", "we", "our",
    "you", "your", "they", "their", "he", "she", "at",
    "from", "by", "as", "be", "been", "have", "has",
    "had", "do", "does", "did", "just", "very", "so",
    "not", "if", "about", "what", "when", "where",
    "who", "which", "there", "here", "all", "can",
    "will", "would", "could", "should", "some", "more",
    "after", "before", "than", "then", "too", "also",
    "socialmedia", "think", "sharing", "thoughts"
}

# 4. Function to clean text for keyword analysis
def prepare_text(text):

    text = str(text).lower()

    words = re.findall(r"\b[a-z]+\b", text)

    filtered_words = [
        word for word in words
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(filtered_words)


df["nlp_text"] = df["cleaned_text"].apply(prepare_text)

# 5. Generate overall word cloud
all_text = " ".join(df["nlp_text"])

if all_text.strip():

    wordcloud = WordCloud(
        width=1600,
        height=800,
        background_color="#17152B",
        colormap="Purples",
        max_words=150,
        collocations=False
    ).generate(all_text)

    plt.figure(figsize=(15, 8))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title(
        "Overall Social Media Word Cloud",
        fontsize=18,
        color="white"
    )
    plt.savefig(
        "output/advanced_nlp/overall_wordcloud.png",
        dpi=300,
        facecolor="#17152B",
        bbox_inches="tight"
    )
    plt.close()

# 6. Generate sentiment-wise word clouds
sentiments = ["Positive", "Negative", "Neutral"]

for sentiment in sentiments:

    sentiment_df = df[
        df["sentiment"].astype(str).str.lower()
        == sentiment.lower()
    ]

    sentiment_text = " ".join(
        sentiment_df["nlp_text"].dropna()
    )

    if sentiment_text.strip():

        wordcloud = WordCloud(
            width=1400,
            height=700,
            background_color="#17152B",
            colormap="Purples",
            max_words=100,
            collocations=False
        ).generate(sentiment_text)

        plt.figure(figsize=(14, 7))
        plt.imshow(wordcloud, interpolation="bilinear")
        plt.axis("off")
        plt.title(
            sentiment + " Sentiment Word Cloud",
            fontsize=18,
            color="white"
        )

        plt.savefig(
            f"output/advanced_nlp/{sentiment.lower()}_wordcloud.png",
            dpi=300,
            facecolor="#17152B",
            bbox_inches="tight"
        )

        plt.close()

# 7. Calculate most frequent words
word_counter = Counter(all_text.split())

word_frequency = pd.DataFrame(
    word_counter.most_common(20),
    columns=["Word", "Frequency"]
)

word_frequency.to_csv(
    "output/advanced_nlp/word_frequency.csv",
    index=False
)

print("\n========== TOP 20 FREQUENT WORDS ==========")
print(word_frequency.to_string(index=False))

# 8. Generate word frequency graph
if not word_frequency.empty:

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=word_frequency,
        x="Frequency",
        y="Word",
        hue="Word",
        palette="Purples",
        legend=False
    )

    plt.title("Top 20 Frequently Used Words")
    plt.xlabel("Frequency")
    plt.ylabel("Words")
    plt.tight_layout()

    plt.savefig(
        "output/advanced_nlp/word_frequency.png",
        dpi=300
    )

    plt.close()

# 9. Identify frequently used two-word phrases (bigrams)
vectorizer = CountVectorizer(
    ngram_range=(2, 2),
    max_features=20
)

if df["nlp_text"].str.strip().ne("").any():

    bigram_matrix = vectorizer.fit_transform(df["nlp_text"])

    bigram_counts = bigram_matrix.sum(axis=0).A1

    bigram_names = vectorizer.get_feature_names_out()

    bigram_frequency = pd.DataFrame({
        "Bigram": bigram_names,
        "Frequency": bigram_counts
    }).sort_values(
        by="Frequency",
        ascending=False
    )

else:

    bigram_frequency = pd.DataFrame(
        columns=["Bigram", "Frequency"]
    )

bigram_frequency.to_csv(
    "output/advanced_nlp/bigram_frequency.csv",
    index=False
)

print("\n========== TOP TWO-WORD PHRASES ==========")
print(bigram_frequency.head(20).to_string(index=False))

# 10. Generate bigram graph
if not bigram_frequency.empty:

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=bigram_frequency.head(15),
        x="Frequency",
        y="Bigram",
        hue="Bigram",
        palette="Purples",
        legend=False
    )

    plt.title("Most Frequently Used Two-Word Phrases")
    plt.xlabel("Frequency")
    plt.ylabel("Two-Word Phrases")
    plt.tight_layout()

    plt.savefig(
        "output/advanced_nlp/bigram_frequency.png",
        dpi=300
    )

    plt.close()

# 11. Save processed keyword dataset
df.to_csv(
    "output/advanced_nlp/keyword_dataset.csv",
    index=False
)

# 12. Completion message
print("\n" + "=" * 55)
print("       ADVANCED NLP ANALYSIS COMPLETED!")
print("=" * 55)

print("\nGenerated files:")
print("1. overall_wordcloud.png")
print("2. positive_wordcloud.png")
print("3. negative_wordcloud.png")
print("4. neutral_wordcloud.png")
print("5. word_frequency.csv")
print("6. word_frequency.png")
print("7. bigram_frequency.csv")
print("8. bigram_frequency.png")
print("9. keyword_dataset.csv")
