# NLP Project — Supervised Learning on Insurance Reviews

## Requirements

```
pandas==2.3.3
numpy==2.0.2
scikit-learn==1.6.1
matplotlib==3.9.4
seaborn==0.13.2
nltk==3.9.2
spacy==3.8.11
gensim==4.4.0
transformers==4.57.6
torch==2.8.0
sentence-transformers==5.1.2
sentencepiece==0.2.1
wordcloud==1.9.6
openpyxl==3.1.5
textblob==0.19.0
streamlit==1.50.0
tensorboard==2.20.0
nbformat==5.10.4
nbconvert==7.17.0
```

Install everything:

```bash
pip install -r README.md 
```

## Notebooks


| Notebook                          | Topic                                                                               |
| --------------------------------- | ----------------------------------------------------------------------------------- |
| `00_data_preparation.ipynb`       | XLSX to CSV conversion, merge, validation                                           |
| `01_data_cleaning_eda.ipynb`      | Cleaning, frequent words, n-grams, spelling correction, visualizations              |
| `02_summary_translation.ipynb`    | Translation of broken reviews, summarization                                        |
| `03_topic_modeling.ipynb`         | LDA topic modeling, topic visualization                                             |
| `04_embeddings.ipynb`             | Word2Vec, GloVe, PCA/t-SNE, TensorBoard, cosine/euclidean distance, semantic search |
| `05_supervised_learning.ipynb`    | TF-IDF + ML, embedding NN, Word2Vec NN, BiLSTM, zero-shot, model comparison         |
| `06_results_interpretation.ipynb` | Confusion matrices, error analysis, sentiment by insurer, feature importance        |


## Streamlit App

Launch the unified app (all features in one, with sidebar navigation):

```bash
python3 -m streamlit run app/main.py
```

Pages available in the app: Sentiment prediction, Prediction explanation, Insurer summary, Review search, RAG Q&A, Extractive QA.

