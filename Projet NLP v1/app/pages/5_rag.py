from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import pipeline as hf_pipeline

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"


@st.cache_data
def _load():
    df = pd.read_csv(DATA / "reviews_cleaned.csv")
    return df[df["avis_en"].notna()].reset_index(drop=True)


@st.cache_resource
def _encoder():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def _generator():
    return hf_pipeline("text2text-generation", model="t5-small", device=-1)


@st.cache_data
def _encode_corpus(texts: list[str]):
    enc = _encoder()
    return enc.encode(texts, batch_size=64, show_progress_bar=False)


df = _load()
corpus = df["avis_en"].tolist()[:5000]

st.header("RAG — Retrieval-Augmented Generation")
st.caption(
    "Ask a question in natural language. The system retrieves the most relevant "
    "reviews then generates an answer grounded in actual customer feedback."
)

question = st.text_input("Your question", placeholder="What do customers think about Direct Assurance pricing?")

run = st.button("Ask", type="primary", use_container_width=True)

if run and question.strip():
    with st.spinner("Searching reviews…"):
        corpus_emb = _encode_corpus(corpus)
        q_emb = _encoder().encode([question])
        sims = np.dot(corpus_emb, q_emb.T).flatten()
        norms = np.linalg.norm(corpus_emb, axis=1) * np.linalg.norm(q_emb) + 1e-8
        sims = sims / norms
        top_idx = sims.argsort()[-5:][::-1]

    st.divider()

    with st.spinner("Generating answer…"):
        context = " ".join([corpus[i][:200] for i in top_idx])
        prompt = f"Based on these customer reviews: {context[:400]} Answer: {question}"
        answer = _generator()(prompt, max_new_tokens=80, do_sample=False)[0]["generated_text"]

    st.subheader("Answer")
    st.success(answer)

    st.subheader("Source reviews")
    for rank, idx in enumerate(top_idx, 1):
        row = df.iloc[idx]
        score = sims[idx]
        with st.expander(f"#{rank}  —  {row.get('assureur', '')}  (similarity {score:.3f})"):
            st.write(str(row["avis_en"])[:400])

elif run:
    st.warning("Please type a question first.")
