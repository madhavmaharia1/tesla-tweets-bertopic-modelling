# Tesla Tweets Unsupervised Topic Modelling with BERTopic

End-to-end Natural Language Processing (NLP) pipeline for discovering and evaluating latent themes across Tesla-related social media discourse using **BERTopic**, dense transformer embeddings, dimensionality reduction, density-based clustering, and quantitative topic quality metrics.

---

## Repository Contents

* **`ict202_tesla_tweets_bertopic_pipeline.py`** — Complete Python preprocessing, BERTopic training, hyperparameter tuning, evaluation, and visualization script.
* **`ict202_tesla_tweets_bertopic_report.docx`** — Technical report covering dataset curation, model comparison, qualitative topic inspection, and business insights.

---

## Pipeline Overview

1. **Text Preprocessing & Filtering:**
   * Cleaned **10,016** raw tweets down to **7,264** high-signal English tweets via deduplication, URL/mention/noise stripping, language filtering, and minimum token-length thresholds.
2. **Embedding, Reduction & Clustering Architecture:**
   * **Embeddings:** `all-MiniLM-L6-v2` (Sentence-Transformers / PyTorch)
   * **Dimensionality Reduction:** UMAP
   * **Clustering:** HDBSCAN
   * **Topic Representation:** Class-based TF-IDF (`CountVectorizer`)
3. **Hyperparameter Experimentation & Evaluation:**
   * Compared two HDBSCAN configurations (`min_samples=10` vs. `min_samples=5`) across **Topic Diversity**, **Gensim `C_V` Coherence**, and **Document Coverage**:
     * **Version 1 (`min_samples=10` — Selected):** 46 topics | Topic Diversity: **0.7413** | `C_V` Coherence: **0.5373** | Coverage: **57.06%**
     * **Version 2 (`min_samples=5`):** Topic Diversity: **0.7364** | `C_V` Coherence: **0.5146** | Coverage: **60.44%**
   * Exported interactive Plotly topic visualizations and serialized the selected model (`safetensors`).

---

## Tech Stack

`Python` · `BERTopic` · `Sentence-Transformers (all-MiniLM-L6-v2)` · `PyTorch` · `UMAP` · `HDBSCAN` · `Scikit-learn` · `Gensim` · `Pandas` · `NumPy` · `Plotly` · `Matplotlib` · `Seaborn`
