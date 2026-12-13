
from pathlib import Path
from io import BytesIO
import html
import re

import streamlit as st
import pandas as pd
import plotly.express as px

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage,
    PageBreak
)
from datetime import datetime
import joblib
# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT = BASE_DIR / "output"
GRAPHS = OUTPUT / "graphs"

# ---------------------------------------------------------
# 2. CUSTOM CSS
# ---------------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #f4f6fa;
        color: #17243a;
    }

    [data-testid="stSidebar"] {
        background-color: #17243a;
    }

    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    [data-testid="stAppViewContainer"] .main,
    [data-testid="stAppViewContainer"] .main p,
    [data-testid="stAppViewContainer"] .main label,
    [data-testid="stAppViewContainer"] .main h1,
    [data-testid="stAppViewContainer"] .main h2,
    [data-testid="stAppViewContainer"] .main h3,
    [data-testid="stAppViewContainer"] .main h4,
    [data-testid="stAppViewContainer"] .main li {
        color: #17243a !important;
    }

    [data-testid="stAppViewContainer"] .main {
        background-color: #f4f6fa;
    }

    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #e1e6ef;
    }

    [data-testid="stMetricLabel"] {
        color: #526078 !important;
    }

    [data-testid="stMetricValue"] {
        color: #17243a !important;
    }

    .stTextInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] {
        color: #17243a !important;
        background-color: #ffffff !important;
    }

    .stDownloadButton button {
        border-radius: 8px;
    }

    .report-heading {
        color: #17243a;
        font-size: 28px;
        font-weight: 700;
        margin-bottom: 15px;
    }

    .info-note {
        background-color: #e9effa;
        padding: 12px;
        border-radius: 8px;
        color: #17243a;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# 3. HELPER FUNCTIONS
# ---------------------------------------------------------

def load_csv(path):
    """Load a CSV file safely."""
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as error:
        st.warning(f"Could not read {path.name}: {error}")

    return pd.DataFrame()


def load_output_csv(folder, filename):
    return load_csv(OUTPUT / folder / filename)


def find_column(dataframe, possible_names):
    """Find a column without depending on capitalization."""
    if dataframe.empty:
        return None

    columns = {str(column).lower(): column for column in dataframe.columns}

    for name in possible_names:
        if name.lower() in columns:
            return columns[name.lower()]

    return None


def find_image(*paths):
    """Return the first existing image path."""
    for path in paths:
        if path and Path(path).exists():
            return Path(path)

    return None


def show_image(paths, caption=None):
    """Display an image if it exists."""
    if not isinstance(paths, (list, tuple)):
        paths = [paths]

    image_path = find_image(*paths)

    if image_path:
        st.image(str(image_path), caption=caption, use_container_width=True)
    else:
        st.info(f"Image not found: {', '.join(str(p) for p in paths)}")


def show_dataframe(dataframe, message="No data available."):
    if dataframe is not None and not dataframe.empty:
        st.dataframe(dataframe, use_container_width=True)
    else:
        st.info(message)


def plot_bar(dataframe, x, y, title, color=None):
    if dataframe.empty or x not in dataframe.columns or y not in dataframe.columns:
        st.info("Not enough data to create this chart.")
        return

    fig = px.bar(
        dataframe,
        x=x,
        y=y,
        color=color,
        title=title,
        template="plotly_white"
    )

    fig.update_layout(
        font_color="#17243a",
        title_font_color="#17243a",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff"
    )

    st.plotly_chart(fig, use_container_width=True)


def add_pdf_table(elements, dataframe, styles, max_rows=30):
    """Add a readable table to the PDF."""
    if dataframe is None or dataframe.empty:
        return

    pdf_header = ParagraphStyle(
        "PDFHeader",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        textColor=colors.white
    )

    pdf_cell = ParagraphStyle(
        "PDFCell",
        parent=styles["Normal"],
        fontSize=8,
        leading=10
    )

    table_data = [[
        Paragraph(html.escape(str(column)), pdf_header)
        for column in dataframe.columns
    ]]

    for _, row in dataframe.head(max_rows).iterrows():
        table_data.append([
            Paragraph(html.escape(str(value)), pdf_cell)
            for value in row
        ])

    available_width = A4[0] - 90
    number_of_columns = max(1, len(dataframe.columns))
    column_width = available_width / number_of_columns

    table = Table(
        table_data,
        colWidths=[column_width] * number_of_columns,
        repeatRows=1
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263c63")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d5dce8")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
    ]))

    elements.append(table)
    elements.append(Spacer(1, 12))


def add_pdf_image(elements, image_path, max_width=6.2 * inch,
                  max_height=3.5 * inch):
    """Add an image to PDF without distorting its proportions."""
    if image_path and Path(image_path).exists():
        try:
            img = PDFImage(str(image_path))
            scale = min(
                max_width / img.imageWidth,
                max_height / img.imageHeight
            )
            img.drawWidth = img.imageWidth * scale
            img.drawHeight = img.imageHeight * scale
            elements.append(img)
            elements.append(Spacer(1, 12))
        except Exception:
            pass


# ---------------------------------------------------------
# PREDICTION HISTORY HELPER
# ---------------------------------------------------------

HISTORY_FILE = OUTPUT / "prediction_history.csv"


def save_prediction(text, method, prediction, confidence=None):
    """Save a prediction permanently in a CSV file."""

    new_record = pd.DataFrame([{
        "Date and Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Input Text": text,
        "Model": method,
        "Predicted Sentiment": prediction,
        "Confidence": (
            round(float(confidence) * 100, 2)
            if confidence is not None else None
        )
    }])

    if HISTORY_FILE.exists():
        try:
            old_records = pd.read_csv(HISTORY_FILE)
            history = pd.concat(
                [old_records, new_record],
                ignore_index=True
            )
        except Exception:
            history = new_record
    else:
        history = new_record

    history.to_csv(HISTORY_FILE, index=False)


def load_prediction_history():
    if HISTORY_FILE.exists():
        try:
            return pd.read_csv(HISTORY_FILE)
        except Exception:
            return pd.DataFrame()

    return pd.DataFrame()



# ---------------------------------------------------------
# 4. LOAD PROJECT DATA
# ---------------------------------------------------------

df = load_csv(OUTPUT / "sentiment_results.csv")

if df.empty:
    df = load_csv(OUTPUT / "cleaned_dataset.csv")

if df.empty:
    st.error(
        "Dataset not found. Please run your preprocessing and "
        "sentiment analysis scripts first."
    )
    st.stop()


sentiment_col = find_column(df, ["sentiment"])
platform_col = find_column(df, ["platform"])
topic_col = find_column(df, ["topic"])
date_col = find_column(df, ["date"])
text_col = find_column(df, ["cleaned_text", "text"])
predicted_col = find_column(
    df, ["predicted_sentiment", "vader_sentiment"]
)
compound_col = find_column(df, ["compound_score", "compound"])


# ---------------------------------------------------------
# 5. SIDEBAR NAVIGATION
# ---------------------------------------------------------

st.sidebar.title("📊 Sentiment Analysis")
st.sidebar.caption("Social Media Analytics Dashboard")
st.sidebar.divider()

pages = [
    "Overview",
    "Sentiment Analysis",
    "Platform Analysis",
    "Date-wise Analysis",
    "Emotion Analysis",
    "Word Clouds & Keywords",
    "PySpark Analysis",
    "ML Model Comparison",
    "Model Evaluation",
    "Live Sentiment Predictor",
"Negative Sentiment Alerts",
"Prediction History",
"PDF Report"
]

page = st.sidebar.radio(
    "Navigate to:",
    pages,
    index=0
)

st.sidebar.divider()
st.sidebar.caption("MCA Academic Project")
st.sidebar.caption("Python | NLP | PySpark | Machine Learning")


# ---------------------------------------------------------
# 6. OVERVIEW PAGE
# ---------------------------------------------------------

if page == "Overview":

    st.title("Social Media Sentiment Analysis")
    st.write(
        "An interactive dashboard for analysing social media "
        "sentiment using Natural Language Processing, Python "
        "and Big Data processing."
    )

    total_records = len(df)

    positive_count = 0
    negative_count = 0
    neutral_count = 0

    if sentiment_col:
        counts = df[sentiment_col].astype(str).str.lower().value_counts()
        positive_count = int(counts.get("positive", 0))
        negative_count = int(counts.get("negative", 0))
        neutral_count = int(counts.get("neutral", 0))

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Positive", f"{positive_count:,}")
    col3.metric("Negative", f"{negative_count:,}")
    col4.metric("Neutral", f"{neutral_count:,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Sentiment Distribution")

        if sentiment_col:
            sentiment_counts = (
                df[sentiment_col]
                .astype(str)
                .str.title()
                .value_counts()
                .reset_index()
            )

            sentiment_counts.columns = ["Sentiment", "Count"]

            fig = px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Count",
                title="Overall Sentiment Distribution",
                template="plotly_white",
                hole=0.35
            )

            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Platform Distribution")

        if platform_col:
            platform_counts = (
                df[platform_col]
                .value_counts()
                .reset_index()
            )

            platform_counts.columns = ["Platform", "Count"]

            plot_bar(
                platform_counts,
                "Platform",
                "Count",
                "Records by Platform"
            )

    st.subheader("Dataset Preview")
    show_dataframe(df.head(10))

    st.info(
        "Dataset note: This project uses a synthetic dataset of "
        "200,000 records. Results demonstrate the project workflow "
        "and should not be interpreted as real-world social media "
        "behaviour."
    )


# ---------------------------------------------------------
# 7. SENTIMENT ANALYSIS PAGE
# ---------------------------------------------------------

elif page == "Sentiment Analysis":

    st.title("Sentiment Analysis")
    st.write("Explore the sentiment labels and VADER predictions.")

    if sentiment_col:
        sentiment_counts = (
            df[sentiment_col]
            .astype(str)
            .str.title()
            .value_counts()
            .reset_index()
        )

        sentiment_counts.columns = ["Sentiment", "Count"]

        plot_bar(
            sentiment_counts,
            "Sentiment",
            "Count",
            "Original Sentiment Distribution",
            "Sentiment"
        )

    if predicted_col:
        st.subheader("VADER Predicted Sentiment")

        predicted_counts = (
            df[predicted_col]
            .astype(str)
            .str.title()
            .value_counts()
            .reset_index()
        )

        predicted_counts.columns = ["Predicted Sentiment", "Count"]

        plot_bar(
            predicted_counts,
            "Predicted Sentiment",
            "Count",
            "VADER Prediction Distribution"
        )

    st.subheader("Sentiment Records")
    show_dataframe(df.head(100))


# ---------------------------------------------------------
# 8. PLATFORM ANALYSIS PAGE
# ---------------------------------------------------------

elif page == "Platform Analysis":

    st.title("Platform-wise Sentiment Analysis")

    if not platform_col or not sentiment_col:
        st.warning("Platform or sentiment column is missing.")
    else:
        platform_summary = (
            df.groupby([platform_col, sentiment_col])
            .size()
            .reset_index(name="Count")
        )

        fig = px.bar(
            platform_summary,
            x=platform_col,
            y="Count",
            color=sentiment_col,
            barmode="group",
            title="Sentiment Distribution Across Platforms",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Platform Summary")
        show_dataframe(platform_summary)

        if topic_col:
            st.subheader("Topic-wise Sentiment")

            topic_summary = (
                df.groupby([topic_col, sentiment_col])
                .size()
                .reset_index(name="Count")
            )

            fig2 = px.bar(
                topic_summary,
                x=topic_col,
                y="Count",
                color=sentiment_col,
                barmode="group",
                title="Topic-wise Sentiment Distribution",
                template="plotly_white"
            )

            st.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------------
# 9. DATE-WISE ANALYSIS PAGE
# ---------------------------------------------------------

elif page == "Date-wise Analysis":

    st.title("Date-wise Sentiment Analysis")

    daily = load_output_csv(
        "date_analysis",
        "daily_sentiment.csv"
    )

    monthly = load_output_csv(
        "date_analysis",
        "monthly_sentiment.csv"
    )

    daily_percentage = load_output_csv(
        "date_analysis",
        "daily_sentiment_percentage.csv"
    )

    if not daily.empty:
        st.subheader("Daily Sentiment Summary")
        show_dataframe(daily.head(100))

    if not monthly.empty:
        st.subheader("Monthly Sentiment Summary")
        show_dataframe(monthly)

    show_image(
        GRAPHS / "daily_sentiment_trends.png",
        "Daily Sentiment Trend"
    )

    show_image(
        GRAPHS / "monthly_sentiment_trends.png",
        "Monthly Sentiment Trend"
    )

    if not daily_percentage.empty:
        st.subheader("Daily Sentiment Percentage")
        show_dataframe(daily_percentage.head(100))


# ---------------------------------------------------------
# 10. EMOTION ANALYSIS PAGE
# ---------------------------------------------------------

elif page == "Emotion Analysis":

    st.title("Emotion Analysis")

    emotion_summary = load_csv(
        OUTPUT / "emotion_summary.csv"
    )

    if emotion_summary.empty:
        emotion_summary = load_csv(
            OUTPUT / "emotion_analysis" / "emotion_summary.csv"
        )

    platform_emotions = load_csv(
        OUTPUT / "platform_emotions.csv"
    )

    if platform_emotions.empty:
        platform_emotions = load_csv(
            OUTPUT / "emotion_analysis" / "platform_emotions.csv"
        )

    st.subheader("Overall Emotion Summary")
    show_dataframe(emotion_summary)

    st.subheader("Emotion Distribution")

    show_image([
        OUTPUT / "emotion_distribution.png",
        GRAPHS / "emotion_distribution.png",
        OUTPUT / "graphs" / "emotion_distribution.png"
    ])

    st.subheader("Platform-wise Emotions")
    show_dataframe(platform_emotions)

    show_image([
        OUTPUT / "platform_emotions.png",
        GRAPHS / "platform_emotions.png"
    ])

    st.info(
        "Emotion detection in this project uses a custom "
        "keyword-based dictionary. It is not a context-aware "
        "trained emotion classification model."
    )


# ---------------------------------------------------------
# 11. WORD CLOUDS AND KEYWORDS PAGE
# ---------------------------------------------------------

elif page == "Word Clouds & Keywords":

    st.title("Word Clouds and Keyword Analysis")

    st.subheader("Overall Word Cloud")

    show_image(
        OUTPUT / "advanced_nlp" / "overall_wordcloud.png"
    )

    st.subheader("Sentiment-wise Word Clouds")

    c1, c2 = st.columns(2)

    with c1:
        st.write("Positive Words")
        show_image(
            OUTPUT / "advanced_nlp" / "positive_wordcloud.png"
        )

        st.write("Negative Words")
        show_image(
            OUTPUT / "advanced_nlp" / "negative_wordcloud.png"
        )

    with c2:
        st.write("Neutral Words")
        show_image(
            OUTPUT / "advanced_nlp" / "neutral_wordcloud.png"
        )

    word_frequency = load_csv(
        OUTPUT / "advanced_nlp" / "word_frequency.csv"
    )

    bigram_frequency = load_csv(
        OUTPUT / "advanced_nlp" / "bigram_frequency.csv"
    )

    st.subheader("Word Frequency")
    show_dataframe(word_frequency.head(20))

    st.subheader("Bigram Frequency")
    show_dataframe(bigram_frequency.head(20))


# ---------------------------------------------------------
# 12. PYSPARK ANALYSIS PAGE
# ---------------------------------------------------------

elif page == "PySpark Analysis":

    st.title("Big Data Analysis Using PySpark")

    st.write(
        "PySpark is used to process and aggregate sentiment "
        "information across platforms and topics."
    )

    sentiment_summary = load_output_csv(
        "pyspark",
        "sentiment_summary.csv"
    )

    platform_summary = load_output_csv(
        "pyspark",
        "platform_summary.csv"
    )

    topic_summary = load_output_csv(
        "pyspark",
        "topic_summary.csv"
    )

    average_scores = load_output_csv(
        "pyspark",
        "average_sentiment_scores.csv"
    )

    st.subheader("Sentiment Summary")
    show_dataframe(sentiment_summary)

    st.subheader("Platform Summary")
    show_dataframe(platform_summary)

    st.subheader("Topic Summary")
    show_dataframe(topic_summary)

    st.subheader("Average Sentiment Scores")
    show_dataframe(average_scores)


# ---------------------------------------------------------
# 13. MACHINE LEARNING MODEL COMPARISON PAGE
# ---------------------------------------------------------

# ---------------------------------------------------------
# ML MODEL COMPARISON AND LIVE PREDICTIONS
# ---------------------------------------------------------

elif page == "ML Model Comparison":

    st.title("Machine Learning Model Comparison")

    st.write(
        "Compare Logistic Regression, Naive Bayes and "
        "Random Forest using the same input sentence."
    )

    MODEL_DIR = OUTPUT / "ml_models"

    model_files = {
        "Logistic Regression": MODEL_DIR / "logistic_regression.pkl",
        "Naive Bayes": MODEL_DIR / "naive_bayes.pkl",
        "Random Forest": MODEL_DIR / "random_forest.pkl"
    }

    # Show saved model performance
    st.subheader("Model Performance")

    comparison = load_csv(
        MODEL_DIR / "model_comparison.csv"
    )

    if not comparison.empty:
        show_dataframe(comparison)

        accuracy_col = find_column(
            comparison,
            ["Accuracy Percentage"]
        )

        model_col = find_column(
            comparison,
            ["Model"]
        )

        if accuracy_col and model_col:
            fig = px.bar(
                comparison,
                x=model_col,
                y=accuracy_col,
                color=model_col,
                title="Accuracy Comparison",
                template="plotly_white"
            )

            fig.update_layout(
                font_color="#17243a",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff"
            )

            st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Model comparison results are not available.")

    st.divider()

    # Interactive prediction comparison
    st.subheader("Compare Predictions")

    comparison_text = st.text_area(
        "Enter a sentence:",
        placeholder="Example: The service was excellent and I loved it!",
        key="comparison_text"
    )

    if st.button("Compare All Models"):

        if not comparison_text.strip():
            st.warning("Please enter some text.")

        else:
            missing_models = [
                name for name, path in model_files.items()
                if not path.exists()
            ]

            if missing_models:
                st.error(
                    "Model files are missing: "
                    + ", ".join(missing_models)
                    + ". Run save_all_models.py first."
                )

            else:
                try:
                    results = []

                    for model_name, model_path in model_files.items():

                        model = joblib.load(model_path)

                        prediction = str(
                            model.predict([comparison_text])[0]
                        )

                        confidence = None

                        if hasattr(model, "predict_proba"):
                            probabilities = model.predict_proba(
                                [comparison_text]
                            )[0]

                            confidence = float(
                                max(probabilities)
                            )

                        results.append({
                            "Model": model_name,
                            "Predicted Sentiment": prediction,
                            "Confidence": (
                                round(confidence * 100, 2)
                                if confidence is not None else None
                            )
                        })

                        # Save each model's prediction
                        save_prediction(
                            comparison_text,
                            model_name,
                            prediction,
                            confidence
                        )

                    result_df = pd.DataFrame(results)

                    st.subheader("Prediction Results")

                    for _, result in result_df.iterrows():

                        st.write(f"**{result['Model']}**")

                        confidence_text = (
                            f"{result['Confidence']:.2f}%"
                            if pd.notna(result["Confidence"])
                            else "Not available"
                        )

                        st.write(
                            f"Prediction: {result['Predicted Sentiment']}"
                        )

                        st.write(
                            f"Model confidence: {confidence_text}"
                        )

                        st.divider()

                    st.subheader("Comparison Table")
                    show_dataframe(result_df)

                    st.success(
                        "All three predictions have been saved "
                        "to Prediction History."
                    )

                except Exception as error:
                    st.error(f"Model prediction failed: {error}")

# ---------------------------------------------------------
# 14. MODEL EVALUATION PAGE
# ---------------------------------------------------------

elif page == "Model Evaluation":

    st.title("Model Evaluation")

    metrics = load_output_csv(
        "evaluation",
        "performance_metrics.csv"
    )

    st.subheader("Performance Metrics")
    show_dataframe(metrics)

    report_path = OUTPUT / "evaluation" / "classification_report.txt"

    if report_path.exists():
        st.subheader("Classification Report")

        with open(report_path, "r", encoding="utf-8") as file:
            st.code(file.read())

    st.subheader("Confusion Matrix")

    show_image(
        OUTPUT / "evaluation" / "confusion_matrix.png"
    )

    st.info(
        "VADER is a lexicon-based sentiment tool. Its predictions "
        "can differ from the original dataset labels, particularly "
        "for neutral or context-dependent text."
    )


# ---------------------------------------------------------
# 15. LIVE SENTIMENT PREDICTOR PAGE
# ---------------------------------------------------------

# ---------------------------------------------------------
# LIVE SENTIMENT PREDICTOR WITH HISTORY
# ---------------------------------------------------------

elif page == "Live Sentiment Predictor":

    st.title("Live Sentiment Predictor")

    st.write(
        "Enter a sentence or social media post to analyse "
        "its sentiment using VADER."
    )

    user_text = st.text_area(
        "Enter your text:",
        placeholder="Example: I really enjoyed this product!"
    )

    if st.button("Analyse Sentiment"):

        if not user_text.strip():
            st.warning("Please enter some text.")

        else:
            try:
                from nltk.sentiment import SentimentIntensityAnalyzer
                import nltk

                try:
                    analyzer = SentimentIntensityAnalyzer()
                except LookupError:
                    nltk.download("vader_lexicon", quiet=True)
                    analyzer = SentimentIntensityAnalyzer()

                scores = analyzer.polarity_scores(user_text)
                compound = scores["compound"]

                if compound >= 0.05:
                    prediction = "Positive"
                elif compound <= -0.05:
                    prediction = "Negative"
                else:
                    prediction = "Neutral"

                st.subheader("Prediction Result")

                if prediction == "Positive":
                    st.success("Positive Sentiment 😊")
                elif prediction == "Negative":
                    st.error("Negative Sentiment 😞")
                else:
                    st.info("Neutral Sentiment 😐")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Positive", scores["pos"])
                col2.metric("Negative", scores["neg"])
                col3.metric("Neutral", scores["neu"])
                col4.metric("Compound", scores["compound"])

                # Save prediction in history
                save_prediction(
                    user_text,
                    "VADER",
                    prediction,
                    None
                )

                st.success("Prediction saved to history!")

            except Exception as error:
                st.error(f"Prediction failed: {error}")

# ---------------------------------------------------------
# 16. NEGATIVE SENTIMENT ALERTS PAGE
# ---------------------------------------------------------

elif page == "Negative Sentiment Alerts":

    st.title("Negative Sentiment Alerts")

    st.write(
        "This section displays records labelled as negative "
        "in the original dataset."
    )

    if sentiment_col:

        negative_data = df[
            df[sentiment_col]
            .astype(str)
            .str.strip()
            .str.lower()
            == "negative"
        ].copy()

        col1, col2 = st.columns(2)

        col1.metric(
            "Negative Records",
            f"{len(negative_data):,}"
        )

        col2.metric(
            "Percentage of Dataset",
            f"{len(negative_data) / len(df) * 100:.2f}%"
        )

        st.subheader("Negative Sentiment Records")

        show_dataframe(negative_data.head(200))

        if not negative_data.empty:
            csv_data = negative_data.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Negative Records CSV",
                data=csv_data,
                file_name="negative_sentiment_records.csv",
                mime="text/csv"
            )

    else:
        st.warning("Sentiment column is not available.")


# ---------------------------------------------------------
# PREDICTION HISTORY PAGE
# ---------------------------------------------------------

elif page == "Prediction History":

    st.title("Prediction History")

    st.write(
        "View all previous predictions made using VADER "
        "and the three machine learning models."
    )

    history = load_prediction_history()

    if history.empty:

        st.info(
            "No prediction history available yet. "
            "Use Live Sentiment Predictor or ML Model Comparison "
            "to generate your first prediction."
        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Predictions", len(history))

        if "Predicted Sentiment" in history.columns:
            col2.metric(
                "Positive Predictions",
                int(
                    (
                        history["Predicted Sentiment"]
                        .astype(str)
                        .str.lower() == "positive"
                    ).sum()
                )
            )

            col3.metric(
                "Negative Predictions",
                int(
                    (
                        history["Predicted Sentiment"]
                        .astype(str)
                        .str.lower() == "negative"
                    ).sum()
                )
            )

        st.divider()

        st.subheader("Prediction Records")

        # Filter by model
        if "Model" in history.columns:
            model_options = [
                "All Models"
            ] + sorted(history["Model"].dropna().unique().tolist())

            selected_model = st.selectbox(
                "Filter by model:",
                model_options
            )

            if selected_model != "All Models":
                filtered_history = history[
                    history["Model"] == selected_model
                ]
            else:
                filtered_history = history.copy()

        else:
            filtered_history = history.copy()

        show_dataframe(
            filtered_history.sort_index(ascending=False)
        )

        # Download history
        csv_data = filtered_history.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        # Clear history
        st.divider()

        if st.button("Clear Prediction History"):
            if HISTORY_FILE.exists():
                HISTORY_FILE.unlink()

            st.success("Prediction history cleared.")
            st.rerun()


# ---------------------------------------------------------
# 17. PDF REPORT PAGE
# ---------------------------------------------------------

elif page == "PDF Report":

    st.title("Project PDF Report")

    st.write(
        "Generate a PDF report containing dataset information, "
        "sentiment analysis, model evaluation and visualisations."
    )

    st.info(
        "The report includes results from the available output files. "
        "Run the project analysis scripts before generating the report."
    )

    if st.button("Generate PDF Report"):

        try:
            pdf_buffer = BytesIO()

            document = SimpleDocTemplate(
                pdf_buffer,
                pagesize=A4,
                rightMargin=45,
                leftMargin=45,
                topMargin=45,
                bottomMargin=45
            )

            styles = getSampleStyleSheet()

            styles.add(ParagraphStyle(
                name="ReportTitle",
                parent=styles["Title"],
                fontSize=20,
                leading=25,
                alignment=TA_CENTER,
                textColor=colors.HexColor("#263c63"),
                spaceAfter=20
            ))

            styles.add(ParagraphStyle(
                name="ReportHeading",
                parent=styles["Heading2"],
                fontSize=14,
                leading=18,
                textColor=colors.HexColor("#263c63"),
                spaceBefore=12,
                spaceAfter=8
            ))

            styles.add(ParagraphStyle(
                name="ReportBody",
                parent=styles["BodyText"],
                fontSize=9,
                leading=13,
                spaceAfter=8
            ))

            elements = []

            # Report title
            elements.append(Paragraph(
                "Social Media Sentiment Analysis",
                styles["ReportTitle"]
            ))

            elements.append(Paragraph(
                "Project Analysis Report",
                styles["Heading2"]
            ))

            elements.append(Spacer(1, 12))

            # Dataset overview
            elements.append(Paragraph(
                "1. Dataset Overview",
                styles["ReportHeading"]
            ))

            overview_data = [
                ["Parameter", "Value"],
                ["Total Records", f"{len(df):,}"],
                ["Total Columns", str(len(df.columns))],
                [
                    "Platforms",
                    str(df[platform_col].nunique())
                    if platform_col else "Not available"
                ],
                [
                    "Topics",
                    str(df[topic_col].nunique())
                    if topic_col else "Not available"
                ]
            ]

            add_pdf_table(
                elements,
                pd.DataFrame(
                    overview_data[1:],
                    columns=overview_data[0]
                ),
                styles
            )

            # Sentiment distribution
            elements.append(Paragraph(
                "2. Sentiment Distribution",
                styles["ReportHeading"]
            ))

            if sentiment_col:
                sentiment_distribution = (
                    df[sentiment_col]
                    .astype(str)
                    .str.title()
                    .value_counts()
                    .reset_index()
                )

                sentiment_distribution.columns = [
                    "Sentiment",
                    "Count"
                ]

                add_pdf_table(
                    elements,
                    sentiment_distribution,
                    styles
                )

            add_pdf_image(
                elements,
                GRAPHS / "sentiment_distribution.png"
            )

            # Platform analysis
            elements.append(Paragraph(
                "3. Platform Analysis",
                styles["ReportHeading"]
            ))

            if platform_col and sentiment_col:
                platform_data = (
                    df.groupby([platform_col, sentiment_col])
                    .size()
                    .reset_index(name="Count")
                )

                add_pdf_table(
                    elements,
                    platform_data,
                    styles
                )

            # VADER evaluation
            elements.append(Paragraph(
                "4. VADER Sentiment Evaluation",
                styles["ReportHeading"]
            ))

            metrics = load_output_csv(
                "evaluation",
                "performance_metrics.csv"
            )

            add_pdf_table(elements, metrics, styles)

            report_path = OUTPUT / "evaluation" / "classification_report.txt"

            if report_path.exists():
                with open(report_path, "r", encoding="utf-8") as file:
                    report_text = file.read()

                safe_report = html.escape(report_text).replace(
                    "\n", "<br/>"
                )

                elements.append(Paragraph(
                    safe_report,
                    styles["ReportBody"]
                ))

            add_pdf_image(
                elements,
                OUTPUT / "evaluation" / "confusion_matrix.png"
            )

            # Machine learning
            elements.append(PageBreak())

            elements.append(Paragraph(
                "5. Machine Learning Model Comparison",
                styles["ReportHeading"]
            ))

            model_comparison = load_output_csv(
                "ml_models",
                "model_comparison.csv"
            )

            add_pdf_table(
                elements,
                model_comparison,
                styles
            )

            add_pdf_image(
                elements,
                OUTPUT / "ml_models" / "model_comparison.png"
            )

            elements.append(Paragraph(
                "The machine learning models were evaluated using "
                "TF-IDF features. The reported performance is based "
                "on the synthetic dataset used in this project and "
                "should not be treated as evidence of real-world "
                "generalisation.",
                styles["ReportBody"]
            ))

            # Emotion analysis
            elements.append(Paragraph(
                "6. Emotion Analysis",
                styles["ReportHeading"]
            ))

            emotion_summary = load_csv(
                OUTPUT / "emotion_summary.csv"
            )

            if emotion_summary.empty:
                emotion_summary = load_csv(
                    OUTPUT / "emotion_analysis" / "emotion_summary.csv"
                )

            add_pdf_table(
                elements,
                emotion_summary,
                styles
            )

            emotion_image = find_image(
                OUTPUT / "emotion_distribution.png",
                GRAPHS / "emotion_distribution.png"
            )

            add_pdf_image(elements, emotion_image)

            elements.append(Paragraph(
                "Emotion detection uses a custom keyword-based "
                "dictionary. It is a rule-based approach and may "
                "not identify context-dependent emotions accurately.",
                styles["ReportBody"]
            ))

            # Advanced NLP
            elements.append(Paragraph(
                "7. Advanced NLP and Word Frequency",
                styles["ReportHeading"]
            ))

            word_frequency = load_csv(
                OUTPUT / "advanced_nlp" / "word_frequency.csv"
            )

            add_pdf_table(
                elements,
                word_frequency.head(20),
                styles
            )

            add_pdf_image(
                elements,
                OUTPUT / "advanced_nlp" / "overall_wordcloud.png"
            )

            # Date analysis
            elements.append(PageBreak())

            elements.append(Paragraph(
                "8. Date-wise Analysis",
                styles["ReportHeading"]
            ))

            monthly = load_output_csv(
                "date_analysis",
                "monthly_sentiment.csv"
            )

            add_pdf_table(
                elements,
                monthly,
                styles
            )

            add_pdf_image(
                elements,
                GRAPHS / "monthly_sentiment_trends.png"
            )

            # PySpark
            elements.append(Paragraph(
                "9. Big Data Analysis Using PySpark",
                styles["ReportHeading"]
            ))

            spark_summary = load_output_csv(
                "pyspark",
                "average_sentiment_scores.csv"
            )

            add_pdf_table(
                elements,
                spark_summary,
                styles
            )

            # Conclusion and limitations
            elements.append(Paragraph(
                "10. Conclusion and Limitations",
                styles["ReportHeading"]
            ))

            conclusion = (
                "This project demonstrates a social media sentiment "
                "analysis workflow using Python, NLP, VADER, TF-IDF, "
                "machine learning, PySpark and Streamlit. The dashboard "
                "presents sentiment distributions, platform comparisons, "
                "emotion summaries, keyword analysis and model evaluation. "
                "The dataset used is synthetic and contains repeated "
                "text patterns. Consequently, high machine learning "
                "scores may reflect the structure of the generated data "
                "rather than performance on real social media content. "
                "Future work can use real, diverse and independently "
                "labelled social media data to validate the approach."
            )

            elements.append(Paragraph(
                conclusion,
                styles["ReportBody"]
            ))

            document.build(elements)

            pdf_buffer.seek(0)

            st.success("PDF report generated successfully!")

            st.download_button(
                label="Download Project PDF Report",
                data=pdf_buffer.getvalue(),
                file_name="Social_Media_Sentiment_Analysis_Report.pdf",
                mime="application/pdf"
            )

        except Exception as error:
            st.error(f"PDF generation failed: {error}")


# ---------------------------------------------------------
# 18. FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "Social Media Sentiment Analysis | Python | NLP | "
    "Machine Learning | PySpark | Streamlit"
)
