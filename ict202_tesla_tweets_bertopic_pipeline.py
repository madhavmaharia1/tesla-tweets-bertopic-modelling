#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ============================================================
# ICT202 - ASSIGNMENT 2
# Topic Modelling Using BERTopic
# Dataset: Tesla Twitter Dataset
# Student Name: Madhav Maharia
# Student Number: 35633154
# ============================================================
# HOW TO RUN
# 1. Download Tesla.csv from the Kaggle dataset below.
# 2. Place Tesla.csv in the same folder as this Python file.
# 3. Install the required libraries using:
#
# pip install pandas numpy matplotlib seaborn torch
# sentence-transformers bertopic umap-learn hdbscan
# gensim scikit-learn plotly safetensors
#
# 4. Run this file using:
#    python ICT202_Assignment2_phythonfile.py
#
# Dataset:
# https://www.kaggle.com/datasets/vishesh1412/twitter-dataset-tesla
#
# The script trains two BERTopic models, evaluates them,
# generates visualisations and saves the selected model.
# ============================================================

# Data manipulation
import pandas as pd
import numpy as np

# Visualisation
import matplotlib.pyplot as plt
import seaborn as sns

# Text processing
import re
import string

# File management
from pathlib import Path

# System and warnings
import warnings
warnings.filterwarnings("ignore")

# Display configuration
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 150)

print("Libraries imported successfully!")


# In[2]:


# ============================================================
# 2. DATASET LOADING
# Load the Tesla Twitter dataset.
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Tesla.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Tesla.csv was not found: {DATA_PATH}"
    )

# Fallback to the current working directory if necessary
if not BASE_DIR.exists():
    BASE_DIR = Path.cwd()

DATA_PATH = BASE_DIR / "Tesla.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Tesla.csv was not found. Expected location: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head().to_string(index=False))


# In[3]:


# ============================================================
# 3. DATASET EXPLORATION
# Examine dataset structure, missing values and duplicates.
# ============================================================

print("DATASET INFORMATION")
df.info()

print("\nDataset dimensions:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum().sort_values(ascending=False))

print("\nDuplicate analysis:")
print("Duplicate Tweet IDs:", df["id"].duplicated().sum())
print("Duplicate Tweet Texts:", df["tweet"].duplicated().sum())
print("Unique Tweets:", df["tweet"].nunique())


# In[4]:


# ============================================================
# 4. LANGUAGE FILTERING
# Retain English tweets for consistent text analysis.
# ============================================================

language_counts = df["language"].value_counts()

print("Language distribution:")
print(language_counts)

print("\nTotal languages:", df["language"].nunique())

# Visualise language distribution
plt.figure(figsize=(10, 5))

language_counts.head(10).plot(kind="bar")

plt.title("Language Distribution of Tesla Tweets")
plt.xlabel("Language")
plt.ylabel("Number of Tweets")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Retain English tweets
df_english = df[df["language"] == "en"].copy()

print("\nEnglish tweets extracted:", len(df_english))
print("Remaining languages:", df_english["language"].nunique())

print("\nSample English tweets:")
print(df_english[["tweet", "language"]].head(10).to_string(index=False))


# In[5]:


# ============================================================
# 5. DUPLICATE REMOVAL
# Remove repeated tweet texts to avoid duplicate analysis.
# ============================================================

print("Tweets before duplicate removal:", len(df_english))

df_clean = df_english.drop_duplicates(
    subset=["tweet"],
    keep="first"
).copy()

print("Tweets after duplicate removal:", len(df_clean))
print("Duplicates removed:", len(df_english) - len(df_clean))


# In[6]:


# ============================================================
# 6. TEXT PREPROCESSING
# Remove URLs, usernames, RT indicators and unnecessary
# punctuation while preserving meaningful hashtag words.
# ============================================================

def clean_tweet(text):

    text = str(text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove Twitter usernames
    text = re.sub(r"@\w+", "", text)

    # Remove RT indicators
    text = re.sub(r"\bRT\b", "", text)

    # Preserve hashtag words but remove hashtag symbol
    text = text.replace("#", "")

    # Remove common HTML entities
    text = re.sub(r"&amp;|&lt;|&gt;", " ", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


df_clean["clean_tweet"] = df_clean["tweet"].apply(clean_tweet)

print("Text preprocessing completed!")

print("\nOriginal tweets:")
print(df_clean["tweet"].head(5).to_string(index=False))

print("\nCleaned tweets:")
print(df_clean["clean_tweet"].head(5).to_string(index=False))


# In[7]:


# ============================================================
# 7. SHORT TWEET FILTERING
# Calculate tweet lengths and remove single-word tweets.
# Tweets containing at least two words are retained.
# ============================================================

df_clean["text_length"] = (
    df_clean["clean_tweet"].str.split().str.len()
)

print("Total tweets before filtering:", len(df_clean))

print("\nTweet length statistics:")
print(df_clean["text_length"].describe())

print("\nEmpty tweets:", (df_clean["text_length"] == 0).sum())

# Examine short tweets
short_tweets = df_clean[
    df_clean["text_length"] <= 3
].sort_values("text_length")

print("\nTweets containing three or fewer words:")
print(short_tweets[["clean_tweet", "text_length"]].head(20).to_string(index=False))

print("\nShort tweet length distribution:")
print(
    df_clean[df_clean["text_length"] <= 3]["text_length"]
    .value_counts()
    .sort_index()
)

# Visualise tweet length distribution
plt.figure(figsize=(10, 5))

plt.hist(df_clean["text_length"], bins=40)

plt.title("Distribution of Tweet Lengths")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# Remove single-word tweets
tweets_before_filter = len(df_clean)

df_clean = df_clean[
    df_clean["text_length"] >= 2
].copy()

print("\nTweets before filtering:", tweets_before_filter)
print("Tweets remaining:", len(df_clean))
print("Tweets removed:", tweets_before_filter - len(df_clean))
print("Minimum tweet length:", df_clean["text_length"].min())

print("\nFinal dataset:", len(df_clean))


# In[8]:


# ============================================================
# 8. SENTENCE TRANSFORMER EMBEDDINGS
# Convert cleaned tweets into numerical sentence embeddings.
# all-MiniLM-L6-v2 produces 384-dimensional embeddings.
# ============================================================

try:
    import torch
    from sentence_transformers import SentenceTransformer

except ImportError as e:
    raise ImportError(
        "Required packages are missing. "
        "Install torch and sentence-transformers."
    ) from e

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

# Preserve original CPU configuration
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("\nSentence Transformer loaded successfully!")
print("Model: all-MiniLM-L6-v2")
print("Device: CPU")

# Generate embeddings
tweets = df_clean["clean_tweet"].tolist()

embeddings = embedding_model.encode(
    tweets,
    show_progress_bar=True,
    batch_size=32
)

print("\nEmbeddings generated successfully!")
print("Number of tweets:", len(tweets))
print("Embedding shape:", embeddings.shape)


# In[9]:


# ============================================================
# 9. TOPIC MODELLING COMPONENTS
# UMAP reduces embedding dimensions.
# HDBSCAN identifies clusters and outliers.
# CountVectorizer extracts representative topic words.
# ============================================================

try:
    from bertopic import BERTopic
    from umap import UMAP
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer

except ImportError as e:
    raise ImportError(
        "BERTopic modelling dependencies are missing."
    ) from e

# UMAP configuration
umap_model = UMAP(
    n_neighbors=15,
    n_components=5,
    min_dist=0.0,
    metric="cosine",
    random_state=42
)

# HDBSCAN configuration - Version 1
hdbscan_model = HDBSCAN(
    min_cluster_size=30,
    min_samples=10,
    metric="euclidean",
    cluster_selection_method="eom",
    prediction_data=True
)

# CountVectorizer configuration
vectorizer_model = CountVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.95
)

print("UMAP configured successfully!")
print("HDBSCAN configured successfully!")
print("CountVectorizer configured successfully!")


# In[10]:


# ============================================================
# 10. BERTOPIC MODEL TRAINING - VERSION 1
# Train the initial model using min_samples=10.
# ============================================================

topic_model = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=vectorizer_model,
    top_n_words=10,
    calculate_probabilities=True,
    verbose=True
)

print("Version 1 BERTopic model initialised!")

# Train the model
topics, probabilities = topic_model.fit_transform(
    tweets,
    embeddings
)

number_topics_v1 = len(set(topics)) - (1 if -1 in topics else 0)
outliers_v1 = topics.count(-1)

print("\nVERSION 1 TRAINING COMPLETED")
print("Total tweets analysed:", len(tweets))
print("Topics discovered:", number_topics_v1)
print("Outlier tweets:", outliers_v1)

topic_info = topic_model.get_topic_info()

print("\nTopic information:")
print(topic_info.head(20).to_string(index=False))

# Inspect topic words
for topic_id in topic_info["Topic"]:

    if topic_id == -1:
        continue

    topic_words = topic_model.get_topic(topic_id)

    print(f"\nTopic {topic_id}:")
    print([word for word, score in topic_words[:10]])


# In[11]:


# ============================================================
# 11. INITIAL TOPIC EVALUATION
# Calculate Version 1 topic diversity and coverage.
# ============================================================

def calculate_diversity(model):

    info = model.get_topic_info()
    valid_topics = info[info["Topic"] != -1]

    all_words = []

    for topic_id in valid_topics["Topic"]:

        words = model.get_topic(topic_id)

        all_words.extend([
            word for word, score in words[:10]
        ])

    if not all_words:
        return 0.0

    return len(set(all_words)) / len(all_words)


diversity_v1 = calculate_diversity(topic_model)

outlier_percentage_v1 = (
    outliers_v1 / len(topics) * 100
)

coverage_v1 = 100 - outlier_percentage_v1

print("VERSION 1 INITIAL EVALUATION")
print("--------------------------------")
print("Topics:", number_topics_v1)
print("Outliers:", outliers_v1)
print("Outlier percentage:", round(outlier_percentage_v1, 2), "%")
print("Topic coverage:", round(coverage_v1, 2), "%")
print("Topic diversity:", round(diversity_v1, 4))


# In[12]:


# ============================================================
# 12. BERTOPIC MODEL TRAINING - VERSION 2
# Train a second model using min_samples=5.
# Separate component instances protect Version 1.
# ============================================================

# Independent UMAP configuration with identical parameters
umap_model_v2 = UMAP(
    n_neighbors=15,
    n_components=5,
    min_dist=0.0,
    metric="cosine",
    random_state=42
)

# HDBSCAN configuration - Version 2
hdbscan_model_v2 = HDBSCAN(
    min_cluster_size=30,
    min_samples=5,
    metric="euclidean",
    cluster_selection_method="eom",
    prediction_data=True
)

# Independent CountVectorizer with identical parameters
vectorizer_model_v2 = CountVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.95
)

topic_model_v2 = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model_v2,
    hdbscan_model=hdbscan_model_v2,
    vectorizer_model=vectorizer_model_v2,
    top_n_words=10,
    calculate_probabilities=True,
    verbose=True
)

topics_v2, probabilities_v2 = topic_model_v2.fit_transform(
    tweets,
    embeddings
)

number_topics_v2 = (
    len(set(topics_v2)) - (1 if -1 in topics_v2 else 0)
)

outliers_v2 = topics_v2.count(-1)

diversity_v2 = calculate_diversity(topic_model_v2)

coverage_v2 = (
    100 - (outliers_v2 / len(topics_v2) * 100)
)

print("\nVERSION 2 TRAINING COMPLETED")
print("Topics discovered:", number_topics_v2)
print("Outlier tweets:", outliers_v2)
print("Topic coverage:", round(coverage_v2, 2), "%")
print("Topic diversity:", round(diversity_v2, 4))

topic_info_v2 = topic_model_v2.get_topic_info()

print("\nVersion 2 topic information:")
print(topic_info_v2.head(20).to_string(index=False))


# In[13]:


# ============================================================
# 13. TOPIC COHERENCE AND DIVERSITY
# Use Gensim C_V coherence to evaluate topic word consistency.
# ============================================================

try:
    import gensim
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel

except ImportError as e:
    raise ImportError(
        "Gensim is required for topic coherence evaluation."
    ) from e

print("Gensim version:", gensim.__version__)

# Prepare text using the fitted CountVectorizer
analyzer = vectorizer_model.build_analyzer()

vocabulary = set(vectorizer_model.get_feature_names_out())

texts = [
    [word for word in analyzer(tweet) if word in vocabulary]
    for tweet in df_clean["clean_tweet"]
]

dictionary = Dictionary(texts)

print("Coherence data prepared!")
print("Dictionary size:", len(dictionary))
print("Documents:", len(texts))


# Extract topic words for each model
def extract_topic_words(model, dictionary):

    topic_words = []

    for topic_id, words in model.get_topics().items():

        if topic_id == -1:
            continue

        filtered_words = [
            word for word, score in words[:10]
            if word in dictionary.token2id
        ]

        if filtered_words:
            topic_words.append(filtered_words)

    return topic_words


topics_v1_words = extract_topic_words(topic_model, dictionary)
topics_v2_words = extract_topic_words(topic_model_v2, dictionary)


# Calculate C_V coherence
coherence_v1 = CoherenceModel(
    topics=topics_v1_words,
    texts=texts,
    dictionary=dictionary,
    coherence="c_v",
    processes=1
).get_coherence()

coherence_v2 = CoherenceModel(
    topics=topics_v2_words,
    texts=texts,
    dictionary=dictionary,
    coherence="c_v",
    processes=1
).get_coherence()

print("\nTOPIC EVALUATION RESULTS")
print("Version 1 diversity:", round(diversity_v1, 4))
print("Version 2 diversity:", round(diversity_v2, 4))
print("Version 1 coherence:", round(coherence_v1, 4))
print("Version 2 coherence:", round(coherence_v2, 4))


# In[14]:


# ============================================================
# 14. FINAL MODEL COMPARISON
# Compare topic count, outliers, diversity, coherence and coverage.
# ============================================================

results = pd.DataFrame({
    "Evaluation Metric": [
        "Number of Topics",
        "Outlier Tweets",
        "Topic Diversity",
        "Topic Coherence (C_V)",
        "Topic Coverage (%)"
    ],

    "Version 1": [
        number_topics_v1,
        outliers_v1,
        diversity_v1,
        coherence_v1,
        coverage_v1
    ],

    "Version 2": [
        number_topics_v2,
        outliers_v2,
        diversity_v2,
        coherence_v2,
        coverage_v2
    ]
})

print("FINAL MODEL COMPARISON")
print(results.round(4).to_string(index=False))

print("\nMODEL COMPARISON COMPLETED")

print(
    "\nVersion 1 has higher topic diversity and coherence."
    if diversity_v1 > diversity_v2 and coherence_v1 > coherence_v2
    else "\nCompare both models using all evaluation metrics."
)


# In[15]:


# ============================================================
# 15. TOPIC VISUALISATIONS
# Visualise the topics discovered by the selected Version 1 model.
# ============================================================

# 1. Intertopic Distance Map
fig_topics = topic_model.visualize_topics()
fig_topics.show()

# 2. Hierarchical Clustering
fig_hierarchy = topic_model.visualize_hierarchy()
fig_hierarchy.show()

# 3. Topic Word Scores
fig_barchart = topic_model.visualize_barchart(
    top_n_topics=10,
    n_words=10
)
fig_barchart.show()

# 4. Topic Similarity Heatmap
fig_heatmap = topic_model.visualize_heatmap()
fig_heatmap.show()

print("All topic visualisations generated successfully!")


# In[16]:


# ============================================================
# 16. SAVE THE BEST MODEL
# Save Version 1 using the original safetensors configuration.
# ============================================================

MODEL_DIR = BASE_DIR / "saved_model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "tesla_bertopic_model"

topic_model.save(
    str(MODEL_PATH),
    serialization="safetensors",
    save_ctfidf=True
)

print("\nBest BERTopic model saved successfully!")
print("Selected model: Version 1")
print("Model location:", MODEL_PATH)

