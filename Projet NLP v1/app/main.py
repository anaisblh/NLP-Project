"""
Insurance Review Analyser — unified Streamlit application.
Launch with:  streamlit run app/main.py
"""
import streamlit as st

st.set_page_config(
    page_title="Insurance Review Analyser",
    page_icon="shield",
    layout="wide",
    initial_sidebar_state="expanded",
)

prediction = st.Page("pages/1_prediction.py", title="Sentiment prediction", icon=":material/thumbs_up_down:")
explanation = st.Page("pages/2_explanation.py", title="Prediction explanation", icon=":material/query_stats:")
summary = st.Page("pages/3_summary.py", title="Insurer summary", icon=":material/summarize:")
retrieval = st.Page("pages/4_retrieval.py", title="Review search", icon=":material/search:")
rag = st.Page("pages/5_rag.py", title="RAG Q&A", icon=":material/forum:")
qa = st.Page("pages/6_qa.py", title="Extractive QA", icon=":material/question_answer:")

nav = st.navigation(
    {
        "Predict": [prediction, explanation],
        "Explore": [summary, retrieval],
        "Ask": [rag, qa],
    }
)

nav.run()
