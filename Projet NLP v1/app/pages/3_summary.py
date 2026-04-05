from pathlib import Path
import pandas as pd, streamlit as st
from transformers import pipeline as hf_pipeline

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"


@st.cache_data
def _load():
    return pd.read_csv(DATA / "reviews_cleaned.csv")


@st.cache_resource
def _summarizer():
    return hf_pipeline("summarization", model="t5-small", device=-1)


df = _load()
train = df[df["type"] == "train"]

st.header("Insurer summary")
st.caption("Pick an insurer to get key metrics, an AI-generated summary, and a sample of their reviews.")

insurer_counts = train["assureur"].value_counts()
insurer_list = insurer_counts[insurer_counts >= 20].index.tolist()
selected = st.selectbox("Insurer", insurer_list, index=0)

subset = train[train["assureur"] == selected]
en_reviews = subset["avis_en"].dropna().tolist()

st.divider()

st.subheader("Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews", f"{len(subset):,}")
c2.metric("Avg. rating", f"{subset['note'].mean():.2f} / 5")
sent = subset["sentiment"].value_counts()
c3.metric("Most common sentiment", sent.index[0].capitalize() if len(sent) else "—")
c4.metric("Products", f"{subset['produit'].nunique()}")

sent_df = sent.rename_axis("sentiment").reset_index(name="count")
st.bar_chart(sent_df, x="sentiment", y="count", horizontal=True)

st.divider()

st.subheader("AI summary")
with st.spinner("Generating summary…"):
    summarizer = _summarizer()
    text_block = " ".join(en_reviews[:30])[:512]
    out = summarizer(text_block, max_new_tokens=80, min_length=25, do_sample=False)
    st.success(out[0]["summary_text"])

st.divider()

st.subheader("Reviews")
display = subset[["note", "sentiment", "produit", "avis_en", "date_publication"]].dropna(subset=["avis_en"])
st.dataframe(display.head(50), use_container_width=True, height=480)
