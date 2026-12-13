
from pyspark.sql import SparkSession
from pyspark.sql.functions import count, avg, round
import os

# 1. Create Spark Session
spark = SparkSession.builder \
    .appName("Social Media Sentiment Analysis") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("======================================")
print(" SOCIAL MEDIA BIG DATA ANALYSIS")
print("======================================")

# 2. Load sentiment results
file_path = "output/sentiment_results.csv"

print("\nLoading dataset using PySpark...")

df = spark.read.csv(
    file_path,
    header=True,
    inferSchema=True
)

print("\nDataset loaded successfully!")

# 3. Display first five records
print("\nFirst Five Records:")
df.show(5, truncate=False)

# 4. Display dataset structure
print("\nDataset Schema:")
df.printSchema()

# 5. Count total records
total_records = df.count()

print("\nTotal Social Media Records:")
print(total_records)

# 6. Sentiment distribution
print("\nSentiment Distribution:")

sentiment_summary = df.groupBy(
    "predicted_sentiment"
).agg(
    count("*").alias("total_posts")
)

sentiment_summary.show()

# 7. Platform-wise sentiment analysis
print("\nPlatform-wise Sentiment Analysis:")

platform_summary = df.groupBy(
    "platform",
    "predicted_sentiment"
).agg(
    count("*").alias("total_posts")
).orderBy("platform")

platform_summary.show()

# 8. Topic-wise sentiment analysis
print("\nTopic-wise Sentiment Analysis:")

topic_summary = df.groupBy(
    "topic",
    "predicted_sentiment"
).agg(
    count("*").alias("total_posts")
)

topic_summary.show()

# 9. Average sentiment score by platform
print("\nAverage Sentiment Score by Platform:")

average_scores = df.groupBy(
    "platform"
).agg(
    round(avg("compound_score"), 3)
    .alias("average_compound_score")
)

average_scores.show()


# 10. Create output folders
os.makedirs("output/pyspark", exist_ok=True)

# 11. Save results using Pandas
# This avoids the Windows Hadoop winutils requirement.

sentiment_summary.toPandas().to_csv(
    "output/pyspark/sentiment_summary.csv",
    index=False
)

platform_summary.toPandas().to_csv(
    "output/pyspark/platform_summary.csv",
    index=False
)

topic_summary.toPandas().to_csv(
    "output/pyspark/topic_summary.csv",
    index=False
)

average_scores.toPandas().to_csv(
    "output/pyspark/average_sentiment_scores.csv",
    index=False
)

print("\n======================================")
print(" BIG DATA PROCESSING COMPLETED!")
print("======================================")

print("\nAll results saved successfully!")
print("Location: output/pyspark/")

# 12. Stop Spark Session
spark.stop()

print("\nSpark Session Closed Successfully!")
