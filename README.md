# 🧠 NLP Embeddings Playground – Word Vectors & Semantic Text Embeddings

An interactive Natural Language Processing platform built using **Python, Streamlit, Gensim, OpenAI API, NumPy, Pandas, and Plotly**. This project demonstrates how static word embeddings (**Word2Vec**, **GloVe**, **FastText**) and semantic text embeddings (**OpenAI `text-embedding-3-small`**) represent text as numerical vectors, handle out-of-vocabulary terms, and measure semantic similarity.

## 🚀 Project Overview

NLP Embeddings Playground connects classical distributed word representations with modern semantic text embeddings through an interactive web application.

The project compares **100-dimensional Word2Vec and FastText models** trained on an included demonstration corpus, **50-dimensional pretrained GloVe vectors**, and **1536-dimensional OpenAI semantic embeddings** to demonstrate vector generation, dimensionality inspection, cosine similarity, and out-of-vocabulary behavior.

It also introduces semantic vector comparison and subword representation concepts through interactive visualization and downloadable vector data.

## ✨ Key Features

### 1. Multi-Method Embedding Engine
- Unified embedding interface across static and API-based models.
- Supports Word2Vec, GloVe, FastText, and OpenAI `text-embedding-3-small`.
- Caches trained and downloaded models in memory using `functools.lru_cache`.
- Computes normalized cosine similarity across sentence pairs.

### 2. Word2Vec Skip-Gram Model
- Trains a 100-dimensional Skip-Gram (`sg=1`) model on an 18-sentence NLP corpus.
- Averages word vectors across tokenized input sentences.
- Tracks and reports missing out-of-vocabulary (OOV) tokens.

### 3. Pretrained GloVe Embeddings
- Loads pretrained 50-dimensional `glove-wiki-gigaword-50` vectors via `gensim.downloader`.
- Automatically downloads pretrained weights on first execution.
- Computes mean sentence vectors while logging ignored OOV terms.

### 4. FastText Subword Representations
- Trains a 100-dimensional FastText model using character n-grams (`min_n=3`, `max_n=6`).
- Generates dense vector representations for unseen word forms.
- Overcomes strict vocabulary lookup limitations of Word2Vec and GloVe.

### 5. OpenAI Semantic Text Embeddings
- Integrates OpenAI `text-embedding-3-small` via the official Python SDK.
- Loads API credentials securely from `.env` using `python-dotenv`.
- Produces 1536-dimensional context-aware semantic text representations.

### 6. Pairwise Cosine Similarity Explorer
- Evaluates semantic similarity between two side-by-side inputs (**Text A** and **Text B**).
- Calculates dot-product cosine similarity scores (`-1.0` to `1.0`).
- Compares directional alignment across different embedding spaces.

### 7. Vector Visualization & CSV Export
- Displays vector dimensions, word counts, and formatted NumPy array previews.
- Renders interactive Plotly Express bar charts for the first 30 dimensions.
- Exports full Text A embedding vectors as downloadable `.csv` files.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Interactive web interface |
| Gensim | Word2Vec, FastText, and pretrained GloVe models |
| OpenAI Python SDK | Semantic text embeddings (`text-embedding-3-small`) |
| NumPy | Vector operations and cosine similarity computation |
| Pandas | Tabular vector formatting and CSV export |
| Plotly Express | Interactive vector dimension visualization |
| python-dotenv | Environment variable and API key management |

## 🏗️ Project Architecture

```text
NLP_Embeddings_Playground/
│
├── app.py
├── embeddings.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md

## ⚙️ Installation & Setup

### Step 1: Clone the Repository

```bash
git clone [https://github.com/ShaikNawazShareef/NLP_Embeddings_Playground.git](https://github.com/ShaikNawazShareef/NLP_Embeddings_Playground.git)
cd NLP_Embeddings_Playground
```

### Step 2: Create a Virtual Environment

```bash
py -3.12 -m venv .venv
```

Activate the environment:

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the root directory and add your OpenAI API key:

```env
OPENAI_API_KEY=your_actual_api_key_here
```

*(Note: Word2Vec, GloVe, and FastText run locally without an API key. GloVe downloads `glove-wiki-gigaword-50` automatically on first use.)*

### Step 5: Run the Application

```bash
streamlit run app.py
```

### Step 6: Open the Application

Visit:

```text
http://localhost:8501
```

## 📊 Natural Language Processing Concepts Demonstrated

- Distributed Word Representations
- Word2Vec Skip-Gram Architecture
- Global Co-Occurrence Statistics (GloVe)
- Subword & Character N-Gram Embeddings (FastText)
- Out-of-Vocabulary (OOV) Token Handling
- Semantic Text Embeddings vs. Static Word Vectors
- Vector Space Cosine Similarity
- High-Dimensional Vector Inspection & Visualization

## 🎯 Learning Outcomes

Through this project, you can understand:

1. How static word embedding models represent words as dense numerical vectors.
2. How Word2Vec, GloVe, and FastText differ in training objectives and subword handling.
3. Why FastText handles unseen word forms better than word-level lookup tables.
4. How sentence-level semantic embeddings differ from averaged static word vectors.
5. How cosine similarity measures semantic relatedness in high-dimensional vector spaces.
6. How interactive dashboards visualize and export high-dimensional NLP embeddings.

## 👨‍💻 Author

**Shaik Nawaz Shareef**

GitHub: https://github.com/ShaikNawazShareef

## ⭐ Acknowledgements

- Streamlit
- Gensim
- OpenAI
- Plotly
- Python Open-Source Community
