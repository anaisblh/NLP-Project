from pathlib import Path
import pandas as pd, streamlit as st
from transformers import pipeline as hf_pipeline

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"


@st.cache_data
def _load():
    return pd.read_csv(DATA / "reviews_cleaned.csv")


@st.cache_resource
def _qa():
    return hf_pipeline("question-answering", model="distilbert-base-cased-distilled-squad", device=-1)


df = _load()
train = df[df["type"] == "train"]

st.header("Extractive QA")
st.caption(
    "Pick an insurer and ask a question. The model scans their reviews "
    "and extracts the best answer span."
)

insurers = sorted(train["assureur"].value_counts().head(20).index.tolist())
selected = st.selectbox("Insurer", insurers, index=None, placeholder="Select an insurer…")

question = st.text_input("Your question", placeholder="What is the main complaint?")

n_reviews = st.slider("Reviews to scan", 5, 50, 20)

run = st.button("Find answer", type="primary", use_container_width=True)

if run and selected and question.strip():
    reviews = train[train["assureur"] == selected]["avis_en"].dropna().head(n_reviews).tolist()

    if not reviews:
        st.warning("No reviews found for this insurer.")
    else:
        qa_model = _qa()
        best_answer, best_score, best_ctx = None, -1, ""

        progress = st.progress(0, text="Scanning reviews…")
        for i, review in enumerate(reviews):
            text = str(review)[:512]
            try:
                result = qa_model(question=question, context=text)
                if result["score"] > best_score:
                    best_score = result["score"]
                    best_answer = result["answer"]
                    best_ctx = text
            except Exception:
                continue
            progress.progress((i + 1) / len(reviews))

        progress.empty()
        st.divider()

        if best_answer:
            st.subheader("Answer")
            st.success(f"{best_answer}")
            st.caption(f"Confidence: {best_score:.1%}")
            st.subheader("Source review")
            highlighted = best_ctx.replace(best_answer, f"**{best_answer}**")
            st.markdown(highlighted[:500])
        else:
            st.warning("Could not find a relevant answer in the reviews.")

elif run:
    st.warning("Please select an insurer and type a question.")
