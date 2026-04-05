from pathlib import Path
import pickle, numpy as np, pandas as pd, streamlit as st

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
feature_names = tfidf.get_feature_names_out()

st.header("Prediction explanation")
st.caption(
    "Enter a review to see the predicted sentiment **and** which words "
    "pushed the model toward each class."
)

review = st.text_area(
    "Review text",
    height=140,
    placeholder="e.g.  Very good price but the customer service is slow…",
)

run = st.button("Explain", type="primary", use_container_width=True)

if run and review.strip():
    X = tfidf.transform([review])
    proba = model.predict_proba(X)[0]
    pred_idx = int(proba.argmax())
    pred_label = le.inverse_transform([pred_idx])[0]

    colour = {"negative": "red", "neutral": "orange", "positive": "green"}[pred_label]
    st.divider()
    st.subheader(f"Prediction: :{colour}[{pred_label.capitalize()}]  ({proba[pred_idx]:.0%})")

    nonzero = X.nonzero()[1]
    input_words = feature_names[nonzero]
    input_tfidf = np.array(X[0, nonzero].todense()).flatten()

    tabs = st.tabs([le.inverse_transform([i])[0].capitalize() for i in range(3)])

    for cls_idx, tab in enumerate(tabs):
        with tab:
            coefs = model.coef_[cls_idx]
            rows = []
            for word, col_idx, tv in zip(input_words, nonzero, input_tfidf):
                rows.append({"word": word, "contribution": coefs[col_idx] * tv})

            if not rows:
                st.info("No matching vocabulary words found in this review.")
                continue

            contrib_df = (
                pd.DataFrame(rows)
                .assign(abs_val=lambda d: d["contribution"].abs())
                .sort_values("abs_val", ascending=False)
                .head(12)
                .drop(columns="abs_val")
            )

            st.bar_chart(
                contrib_df.set_index("word"),
                horizontal=True,
                color=["#27ae60" if cls_idx == pred_idx else "#95a5a6"],
            )

elif run:
    st.warning("Please enter a review first.")
