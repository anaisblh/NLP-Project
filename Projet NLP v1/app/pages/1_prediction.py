from pathlib import Path
import pickle, numpy as np, streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"


@st.cache_resource
def _load():
    with open(DATA / "tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(DATA / "logreg_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(DATA / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return tfidf, model, le


tfidf, model, le = _load()

st.header("Sentiment prediction")
st.caption("Paste an insurance review in English — the model returns a sentiment label and confidence scores.")

review = st.text_area(
    "Review text",
    height=140,
    placeholder="e.g.  The customer service was terrible, I waited 3 months for my claim to be processed…",
)

run = st.button("Analyse", type="primary", use_container_width=True)

if run and review.strip():
    X = tfidf.transform([review])
    proba = model.predict_proba(X)[0]
    pred_idx = int(proba.argmax())
    pred_label = le.inverse_transform([pred_idx])[0]

    label_cfg = {
        "negative": ("Negative", "1 – 2 stars", "red"),
        "neutral":  ("Neutral",  "3 stars",     "orange"),
        "positive": ("Positive", "4 – 5 stars", "green"),
    }
    nice_name, stars, colour = label_cfg[pred_label]

    st.divider()
    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.subheader(f":{colour}[{nice_name}]")
        st.markdown(f"Estimated star range: **{stars}**")
    with col_right:
        st.metric("Confidence", f"{proba[pred_idx]:.0%}")

    st.markdown("##### Class probabilities")
    for idx in range(3):
        name = le.inverse_transform([idx])[0].capitalize()
        st.progress(float(proba[idx]), text=f"{name}  —  {proba[idx]:.1%}")

elif run:
    st.warning("Please enter a review first.")
