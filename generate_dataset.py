
import pandas as pd
import random
import os
from datetime import datetime, timedelta

# ==========================================
# SOCIAL MEDIA DATASET GENERATOR
# Target: 200,000 records
# ==========================================

TOTAL_RECORDS = 200000
OUTPUT_FILE = "dataset/social_media_sentiment_dataset_200k.csv"

random.seed(42)

platforms = [
    "Facebook",
    "Instagram",
    "Twitter",
    "YouTube"
]

topics = [
    "Technology", "Education", "Entertainment",
    "Sports", "Politics", "Fashion", "Food",
    "Travel", "Business", "Gaming", "Health",
    "Lifestyle"
]

# Sentiment labels and numeric targets
sentiment_values = {
    "Positive": 4,
    "Negative": 0,
    "Neutral": 2
}

# 40% Positive, 30% Negative, 30% Neutral
sentiment_counts = {
    "Positive": 20000,
    "Negative": 15000,
    "Neutral": 15000
}

positive_templates = [
    "I absolutely love {topic}. This is amazing!",
    "Really happy with the latest {topic} updates.",
    "Fantastic experience with {topic}. Highly recommended!",
    "This is wonderful. I am impressed by {topic}.",
    "Best experience ever! {topic} is getting better.",
    "Excellent work! Everything is impressive.",
    "I enjoyed this so much. Truly outstanding!",
    "Amazing effort and brilliant results in {topic}.",
    "Very satisfied with this. Keep up the great work!",
    "This made my day. Absolutely brilliant!",
    "I am excited about the future of {topic}.",
    "Such a positive experience. Loved every moment!",
    "Great improvement and excellent quality!",
    "This deserves appreciation. Really impressive!",
    "One of the best things I have experienced recently."
]

negative_templates = [
    "I am very disappointed with {topic}. Terrible experience.",
    "This is frustrating. Nothing is working properly.",
    "Worst experience ever. Very poor performance.",
    "I really dislike these {topic} updates.",
    "Completely unhappy with this. Very disappointing.",
    "This is a waste of time. Extremely poor quality.",
    "Not impressed at all. This needs improvement.",
    "Terrible experience. I would not recommend this.",
    "Very annoying and frustrating. Expected much better.",
    "I regret spending my time on this.",
    "The quality is poor and the service is disappointing.",
    "This experience was extremely unpleasant.",
    "I expected better results. Very dissatisfied.",
    "Nothing about this experience was good.",
    "This has caused unnecessary problems and frustration."
]

neutral_templates = [
    "Today I read an update about {topic}.",
    "Here is some information related to {topic}.",
    "The latest {topic} update was released today.",
    "I watched a discussion about {topic}.",
    "This post contains details about {topic}.",
    "There are several developments in {topic}.",
    "Sharing a few thoughts about {topic}.",
    "The event related to {topic} took place today.",
    "I am following the latest news about {topic}.",
    "This is an update regarding {topic}.",
    "The meeting about {topic} is scheduled for Monday.",
    "The report includes information about {topic}.",
    "A new announcement regarding {topic} was published.",
    "The event will begin at 10 am tomorrow.",
    "This article discusses recent changes in {topic}."
]

templates = {
    "Positive": positive_templates,
    "Negative": negative_templates,
    "Neutral": neutral_templates
}

first_names = [
    "Aarav", "Ananya", "Riya", "Arjun", "Simran",
    "Rahul", "Priya", "Karan", "Neha", "Aman",
    "Isha", "Kabir", "Meera", "Rohan", "Sana",
    "Dev", "Aisha", "Vikram", "Nisha", "Aditya"
]

hashtags = [
    "#trending", "#socialmedia", "#latestupdate",
    "#discussion", "#community", "#news",
    "#technology", "#lifestyle", "#today"
]

start_date = datetime(2025, 1, 1)
end_date = datetime(2026, 12, 31)

date_range = (end_date - start_date).days

os.makedirs("dataset", exist_ok=True)

records_per_platform = TOTAL_RECORDS // len(platforms)

print("Starting dataset generation...")
print("Target records:", TOTAL_RECORDS)

all_records = []

for platform in platforms:

    print(f"\nGenerating {platform} records...")

    platform_records = []

    for sentiment, count in sentiment_counts.items():

        for _ in range(count):

            topic = random.choice(topics)

            template = random.choice(templates[sentiment])

            post_text = template.format(topic=topic)

            if random.random() < 0.35:
                post_text += " " + random.choice(hashtags)

            if random.random() < 0.10:
                post_text += random.choice([" 😊", " 👍", " ❤️", " 😡"])

            username = (
                random.choice(first_names).lower()
                + "_"
                + str(random.randint(1000, 999999))
            )

            post_date = start_date + timedelta(
                days=random.randint(0, date_range),
                seconds=random.randint(0, 86399)
            )

            date_string = post_date.strftime(
                "%a %b %d %H:%M:%S UTC %Y"
            )

            record_id = len(all_records) + len(platform_records) + 1

            platform_records.append({
                "target": sentiment_values[sentiment],
                "id": record_id,
                "date": date_string,
                "flag": "NO_QUERY",
                "user": username,
                "text": post_text,
                "platform": platform,
                "topic": topic,
                "sentiment": sentiment
            })

    random.shuffle(platform_records)
    all_records.extend(platform_records)

    print(f"{platform}: {len(platform_records)} records generated.")

# Shuffle all platform records
random.shuffle(all_records)

# Create DataFrame with original column order
df = pd.DataFrame(
    all_records,
    columns=[
        "target",
        "id",
        "date",
        "flag",
        "user",
        "text",
        "platform",
        "topic",
        "sentiment"
    ]
)

# Save dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\n================================")
print("DATASET GENERATION COMPLETED")
print("================================")

print("Total records:", len(df))
print("\nPlatform distribution:")
print(df["platform"].value_counts())

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nDataset shape:", df.shape)
print("\nSaved at:", OUTPUT_FILE)
