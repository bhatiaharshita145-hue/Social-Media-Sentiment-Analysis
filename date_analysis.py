
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 55)
print("          DATE-WISE SENTIMENT TREND ANALYSIS")
print("=" * 55)

# 1. Load dataset
df = pd.read_csv("output/cleaned_dataset.csv")

print("\nDataset loaded successfully!")
print("Total records:", len(df))

# 2. Check required columns
if "date" not in df.columns or "sentiment" not in df.columns:
    raise ValueError("Dataset must contain date and sentiment columns.")

# 3. Convert date column into datetime format
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
    utc=True
)

# Remove timezone information after conversion
df["date"] = df["date"].dt.tz_convert(None)

# Remove invalid dates
df = df.dropna(subset=["date"]).copy()

# 4. Extract date information
df["analysis_date"] = df["date"].dt.date
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month_name()
df["day"] = df["date"].dt.day_name()

print("\nValid date records:", len(df))
print("Date range:", df["date"].min(), "to", df["date"].max())

if df.empty:
    raise ValueError("No valid dates found in the dataset.")

# 5. Create output directories
os.makedirs("output/date_analysis", exist_ok=True)
os.makedirs("output/graphs", exist_ok=True)

# 6. Daily sentiment counts
daily_sentiment = pd.crosstab(
    df["analysis_date"],
    df["sentiment"]
).reset_index()

daily_sentiment.to_csv(
    "output/date_analysis/daily_sentiment.csv",
    index=False
)

print("\n========== DAILY SENTIMENT SUMMARY ==========")
print(daily_sentiment.head(10).to_string(index=False))

# 7. Plot daily sentiment trends
sentiment_columns = [
    column for column in ["Positive", "Negative", "Neutral"]
    if column in daily_sentiment.columns
]

plt.figure(figsize=(14, 7))

for sentiment in sentiment_columns:
    plt.plot(
        daily_sentiment["analysis_date"],
        daily_sentiment[sentiment],
        marker="o",
        linewidth=2,
        label=sentiment
    )

plt.title("Daily Social Media Sentiment Trends", fontsize=16)
plt.xlabel("Date")
plt.ylabel("Number of Posts")
plt.xticks(rotation=45)
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    "output/graphs/daily_sentiment_trends.png",
    dpi=300
)

plt.close()

# 8. Monthly sentiment analysis
monthly_sentiment = pd.crosstab(
    df["month"],
    df["sentiment"]
)

month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_sentiment = monthly_sentiment.reindex(
    [month for month in month_order if month in monthly_sentiment.index]
)

monthly_sentiment.to_csv(
    "output/date_analysis/monthly_sentiment.csv"
)

# 9. Platform-wise daily sentiment analysis
if "platform" in df.columns:

    platform_daily = (
        df.groupby(["analysis_date", "platform", "sentiment"])
        .size()
        .reset_index(name="post_count")
    )

    platform_daily.to_csv(
        "output/date_analysis/platform_daily_sentiment.csv",
        index=False
    )

# 10. Daily percentage distribution
daily_percentage = pd.crosstab(
    df["analysis_date"],
    df["sentiment"],
    normalize="index"
).mul(100).reset_index()

daily_percentage.to_csv(
    "output/date_analysis/daily_sentiment_percentage.csv",
    index=False
)

# 11. Monthly sentiment graph
monthly_sentiment.plot(
    kind="bar",
    figsize=(12, 7),
    colormap="Purples"
)

plt.title("Monthly Sentiment Distribution")
plt.xlabel("Month")
plt.ylabel("Number of Posts")
plt.xticks(rotation=35)
plt.tight_layout()

plt.savefig(
    "output/graphs/monthly_sentiment_trends.png",
    dpi=300
)

plt.close()

# 12. Completion message
print("\n" + "=" * 55)
print("       DATE-WISE ANALYSIS COMPLETED!")
print("=" * 55)

print("\nGenerated files:")
print("1. daily_sentiment.csv")
print("2. monthly_sentiment.csv")
print("3. platform_daily_sentiment.csv")
print("4. daily_sentiment_percentage.csv")
print("5. daily_sentiment_trends.png")
print("6. monthly_sentiment_trends.png")
