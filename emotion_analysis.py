
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

print("=" * 55)
print("             EMOTION DETECTION SYSTEM")
print("=" * 55)

# 1. Load cleaned dataset
df = pd.read_csv("output/cleaned_dataset.csv")

df = df.dropna(subset=["cleaned_text"]).copy()
df["cleaned_text"] = df["cleaned_text"].astype(str)
df = df[df["cleaned_text"].str.strip() != ""]

print("\nDataset loaded successfully!")
print("Total posts:", len(df))

# 2. Define emotion keywords
emotion_words = {
    "joy": [
        "happy", "love", "excellent", "amazing", "wonderful",
        "great", "excited", "enjoy", "awesome", "delighted",
        "fantastic", "pleased", "beautiful", "success"
    ],

    "sadness": [
        "sad", "unhappy", "disappointed", "lonely", "miss",
        "upset", "depressed", "cry", "heartbroken", "hurt",
        "regret", "poor", "failure"
    ],

    "anger": [
        "angry", "hate", "furious", "annoyed", "irritated",
        "worst", "terrible", "awful", "frustrated", "rude",
        "disgusting", "unacceptable"
    ],

    "fear": [
        "afraid", "scared", "fear", "worried", "anxious",
        "nervous", "risk", "danger", "threat", "unsafe",
        "panic"
    ],

    "surprise": [
        "surprised", "unexpected", "shocked", "wow",
        "unbelievable", "astonished", "suddenly",
        "incredible", "amazed"
    ],

    "disgust": [
        "disgusting", "gross", "awful", "nasty",
        "revolting", "horrible", "unpleasant"
    ],

    "trust": [
        "trust", "reliable", "honest", "safe", "secure",
        "confident", "dependable", "loyal", "faithful"
    ],

    "anticipation": [
        "expect", "waiting", "hope", "upcoming", "future",
        "soon", "planning", "looking forward", "ready",
        "eager"
    ]
}

# 3. Emotion detection function
def detect_emotions(text):

    text = str(text).lower()

    # Extract words from text
    words = re.findall(r"\b\w+\b", text)

    emotion_scores = {}

    # Count emotion-related words
    for emotion, keywords in emotion_words.items():

        count = 0

        for keyword in keywords:

            if " " in keyword:
                count += text.count(keyword)
            else:
                count += words.count(keyword)

        emotion_scores[emotion] = count

    # Find dominant emotion
    if sum(emotion_scores.values()) == 0:

        dominant_emotion = "No dominant emotion"

    else:

        dominant_emotion = max(
            emotion_scores,
            key=emotion_scores.get
        )

    return pd.Series({
        **emotion_scores,
        "dominant_emotion": dominant_emotion
    })


# 4. Apply emotion detection
print("\nAnalysing emotions...")

emotion_results = df["cleaned_text"].apply(
    detect_emotions
)

df = pd.concat(
    [
        df.reset_index(drop=True),
        emotion_results.reset_index(drop=True)
    ],
    axis=1
)

# 5. Create output directories
os.makedirs("output/emotion_analysis", exist_ok=True)
os.makedirs("output/graphs", exist_ok=True)

# 6. Save post-wise emotion results
df.to_csv(
    "output/emotion_analysis/emotion_results.csv",
    index=False
)

# 7. Calculate emotion distribution
emotion_distribution = (
    df["dominant_emotion"]
    .value_counts()
    .reset_index()
)

emotion_distribution.columns = [
    "Emotion",
    "Number of Posts"
]

print("\n========== EMOTION DISTRIBUTION ==========")
print(emotion_distribution.to_string(index=False))

emotion_distribution.to_csv(
    "output/emotion_analysis/emotion_summary.csv",
    index=False
)

# 8. Generate emotion distribution graph
plt.figure(figsize=(11, 6))

sns.barplot(
    data=emotion_distribution,
    x="Emotion",
    y="Number of Posts",
    hue="Emotion",
    palette="Purples",
    legend=False
)

plt.title("Social Media Emotion Distribution", fontsize=16)
plt.xlabel("Detected Emotion")
plt.ylabel("Number of Posts")
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    "output/graphs/emotion_distribution.png",
    dpi=300
)

plt.close()

# 9. Platform-wise emotion analysis
if "platform" in df.columns:

    platform_emotions = pd.crosstab(
        df["platform"],
        df["dominant_emotion"]
    )

    platform_emotions.to_csv(
        "output/emotion_analysis/platform_emotions.csv"
    )

    plt.figure(figsize=(12, 7))

    sns.heatmap(
        platform_emotions,
        annot=True,
        fmt="d",
        cmap="Purples"
    )

    plt.title("Platform-wise Emotion Analysis")
    plt.xlabel("Detected Emotion")
    plt.ylabel("Social Media Platform")
    plt.tight_layout()

    plt.savefig(
        "output/graphs/platform_emotions.png",
        dpi=300
    )

    plt.close()

# 10. Display sample results
print("\n========== SAMPLE EMOTION RESULTS ==========")

print(
    df[["cleaned_text", "dominant_emotion"]]
    .head(10)
    .to_string(index=False)
)

# 11. Completion message
print("\n" + "=" * 55)
print("       EMOTION DETECTION COMPLETED!")
print("=" * 55)

print("\nGenerated files:")
print("1. emotion_results.csv")
print("2. emotion_summary.csv")
print("3. platform_emotions.csv")
print("4. emotion_distribution.png")
print("5. platform_emotions.png")
