from pathlib import Path
import pandas as pd, streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"


@st.cache_data
def _load():
    return pd.read_csv(DATA / "reviews_cleaned.csv")


df = _load()

st.header("Review search")
st.caption("Find reviews by keyword, insurer, product, rating, or sentiment.")

with st.container():
    c1, c2, c3 = st.columns(3)
    keyword = c1.text_input("Keyword", placeholder="accident, refund, price…")
    insurers = ["All"] + sorted(df["assureur"].unique().tolist())
    sel_insurer = c2.selectbox("Insurer", insurers)
    products = ["All"] + sorted(df["produit"].unique().tolist())
    sel_product = c3.selectbox("Product", products)

    c4, c5 = st.columns(2)
    star_range = c4.slider("Star rating", 1, 5, (1, 5))
    sentiments = c5.multiselect(
        "Sentiment",
        ["negative", "neutral", "positive"],
        default=["negative", "neutral", "positive"],
    )

out = df.copy()

if keyword:
    mask = (
        out["avis_en"].fillna("").str.contains(keyword, case=False, na=False)
        | out["avis"].fillna("").str.contains(keyword, case=False, na=False)
    )
    out = out[mask]

if sel_insurer != "All":
    out = out[out["assureur"] == sel_insurer]

if sel_product != "All":
    out = out[out["produit"] == sel_product]

out = out[out["note"].between(*star_range) | out["note"].isna()]

if sentiments:
    out = out[out["sentiment"].isin(sentiments) | out["sentiment"].isna()]

st.divider()
st.markdown(f"**{len(out):,}** reviews match your filters")

cols = ["note", "assureur", "produit", "sentiment", "avis_en", "date_publication"]
available = [c for c in cols if c in out.columns]
st.dataframe(out[available].head(200), use_container_width=True, height=540)
