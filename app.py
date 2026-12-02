import io
import os
import zipfile
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
LOCAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spam_data.tsv")

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
[data-testid="stMetric"] {border: 1px solid rgba(26,158,143,0.35); border-left: 5px solid #1A9E8F; padding: 12px 16px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

SAMPLES = {
    "Select a sample...": "",
    "Prize draw (spam)": "Congratulations! You have won a free entry in our prize draw. Call now!",
    "Cash reward (spam)": "URGENT! Your account has been selected for a cash reward. Claim today.",
    "Library meeting (ham)": "Hey, are we still meeting at the library at 4?",
    "Class reminder (ham)": "Please bring the notebook to class tomorrow.",
}


def fill_sample():
    st.session_state["msg"] = SAMPLES[st.session_state["sample"]]


@st.cache_data
def load_dataset():
    # 1) Use the local copy (works offline). 2) Fall back to downloading from UCI.
    if os.path.exists(LOCAL_FILE):
        df = pd.read_csv(LOCAL_FILE, sep="\t", header=None, names=["label", "message"], encoding="utf-8")
    else:
        request = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            raw_zip = response.read()
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            filename = next(n for n in zf.namelist() if n.endswith("SMSSpamCollection"))
            with zf.open(filename) as f:
                df = pd.read_csv(f, sep="\t", header=None, names=["label", "message"], encoding="utf-8")
    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].astype(str)
    return df.dropna()


@st.cache_resource
def train_model():
    df = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.20, random_state=42, stratify=df["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))),
        ("classifier", MultinomialNB(alpha=0.1))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions, labels=["ham", "spam"])
    report = classification_report(y_test, predictions, labels=["ham", "spam"], output_dict=True, zero_division=0)
    return df, model, accuracy, cm, report, len(X_train), len(X_test)


st.title("📩 SMS Spam Detection System")
st.caption("A Machine Learning project using TF-IDF and Multinomial Naive Bayes")

with st.sidebar:
    st.header("About this project")
    st.write("This application classifies an SMS message as **Spam** or **Ham (Not Spam)**.")
    st.write("**Model:** Multinomial Naive Bayes")
    st.write("**Text features:** TF-IDF")
    st.divider()
    st.caption("Dataset: UCI SMS Spam Collection")
    st.caption("Educational demonstration — predictions can be incorrect.")

try:
    with st.spinner("Loading dataset and training the machine learning model..."):
        df, model, accuracy, cm, report, train_count, test_count = train_model()
except Exception as exc:
    st.error("The dataset could not be loaded. Make sure spam_data.tsv is in the same folder as app.py.")
    st.code(str(exc))
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total SMS messages", f"{len(df):,}")
c2.metric("Training messages", f"{train_count:,}")
c3.metric("Test messages", f"{test_count:,}")
c4.metric("Test accuracy", f"{accuracy * 100:.2f}%")

st.divider()
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.subheader("🔍 Test an SMS message")
    st.selectbox("Try a sample message:", list(SAMPLES.keys()), key="sample", on_change=fill_sample)
    message = st.text_area(
        "Enter the message you want to check:",
        key="msg",
        placeholder="Example: Congratulations! You have won a free prize. Call now!",
        height=130,
    )
    if st.button("Analyze message", type="primary"):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            prediction = model.predict([message])[0]
            probabilities = model.predict_proba([message])[0]
            classes = list(model.named_steps["classifier"].classes_)
            confidence = float(probabilities[classes.index(prediction)]) * 100
            with st.container(border=True):
                if prediction == "spam":
                    st.error("🚨 SPAM MESSAGE DETECTED")
                    st.write("The model identifies this message as **Spam**.")
                else:
                    st.success("✅ NOT SPAM (HAM)")
                    st.write("The model identifies this message as **Not Spam**.")
                st.progress(int(round(confidence)))
                st.write(f"Model confidence: **{confidence:.1f}%**")
                st.caption("Confidence is the model's estimated probability, not a guarantee that the prediction is correct.")

with right:
    st.subheader("📊 Dataset overview")
    counts = df["label"].value_counts().reindex(["ham", "spam"]).fillna(0)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.bar(["Not Spam (Ham)", "Spam"], counts.values, color=["#4C78A8", "#E45756"])
    ax.set_ylabel("Number of messages")
    ax.set_title("Class distribution")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Not Spam: {int(counts['ham']):,} | Spam: {int(counts['spam']):,}")

st.divider()
st.subheader("🧪 Model evaluation")
st.write("The model is evaluated on a test set that was not used during training.")
e1, e2 = st.columns(2)
with e1:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="BuGn")
    ax.set_xticks([0, 1], labels=["Ham", "Spam"])
    ax.set_yticks([0, 1], labels=["Ham", "Spam"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title("Confusion Matrix")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center",
                color="white" if value > cm.max() / 2 else "black", fontsize=13)
    st.pyplot(fig)
    plt.close(fig)
with e2:
    st.markdown("**Classification report**")
    report_df = pd.DataFrame(report).T
    st.dataframe(report_df.loc[["ham", "spam"], ["precision", "recall", "f1-score", "support"]].rename(
        index={"ham": "Not Spam (Ham)", "spam": "Spam"}
    ).style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}))

with st.expander("See sample dataset rows"):
    st.dataframe(df.head(10))

with st.expander("How the system works"):
    st.markdown("""
    1. **Dataset:** The UCI SMS Spam Collection contains labelled SMS messages.
    2. **Preprocessing and feature extraction:** TF-IDF converts message text into numerical features.
    3. **Training:** Multinomial Naive Bayes learns patterns associated with spam and ham messages.
    4. **Testing:** A separate 20% test set measures how well the model works on unseen messages.
    5. **Prediction:** The trained pipeline classifies a new message as spam or ham.
    """)

st.caption("Built for an academic AIML demonstration. Always verify suspicious messages independently.")
