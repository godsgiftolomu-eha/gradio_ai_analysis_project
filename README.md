# Product Analytics & AI Assistant

A full-stack data analytics project combining **Exploratory Data Analysis**, **Machine Learning**, and a **Groq-powered RAG chatbot** — all served through an interactive Gradio interface.

---

## Overview

Built on a dataset of **1 000 product records** covering categories, brands, prices, stock levels, colours, sizes, and availability status. The app is split into three standalone pages:

| Page | What it does |
|---|---|
| EDA Analysis | Interactive charts exploring every dimension of the data |
| Machine Learning | Supervised learning for availability prediction and price estimation |
| AI Product Assistant | Natural-language Q&A powered by a LangGraph RAG agent |

---

## Project Structure

```
gradio_project/
├── app.py                    # Main Gradio app — assembles all 3 pages
├── config.py                 # Central config (API keys, paths, hyperparams)
├── eda_analysis.py           # EDA functions — return Plotly figures
├── ml_pipeline.py            # Feature engineering, model training, live prediction
├── rag_agent.py              # LangGraph RAG agent with FAISS + Groq
├── products-1000.csv         # Raw dataset (1 000 products, 13 columns)
├── products_rag_subset.csv   # PII-safe subset for the RAG vector store (auto-generated)
├── requirements.txt          # Python dependencies
└── .env                      # API keys (not committed to version control)
```

---

## Setup

### 1. Clone / copy the project folder

```bash
cd gradio_project
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root (one already exists if you cloned this):

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get a free API key at [console.groq.com](https://console.groq.com).

### 5. Run the app

```bash
python app.py
```

Then open **http://localhost:7860** in your browser.

> Startup takes ~1–2 minutes the first time — the embedding model downloads and the FAISS index is built.

---

## Dataset

`products-1000.csv` — 1 000 synthetic product records with 13 columns:

| Column | Type | Description |
|---|---|---|
| Index | int | Row identifier |
| Name | str | Product name |
| Description | str | Short product description |
| Brand | str | Brand name (996 unique) |
| Category | str | Product category (34 unique) |
| Price | int | Price in USD (1–999) |
| Currency | str | Always USD |
| Stock | int | Units in inventory (2–999) |
| EAN | int | Barcode — **removed from RAG subset** |
| Color | str | Product colour (140 unique) |
| Size | str | Product size (18 options) |
| Availability | str | One of 6 statuses (see below) |
| Internal ID | int | Internal reference — **removed from RAG subset** |

**Availability statuses:** `in_stock` · `limited_stock` · `backorder` · `pre_order` · `out_of_stock` · `discontinued`

---

## Page 1 — EDA Analysis

Five sub-tabs with 14 pre-rendered interactive Plotly charts:

- **Data Overview** — column summary stats, raw data preview
- **Price & Stock** — histograms, box plots, price tier donut, price vs stock scatter
- **Availability** — donut + bar breakdown, violin plots, dual-axis avg price/stock
- **Categories** — horizontal bar (count + avg price), box plots by category, category × availability heatmap
- **Brands & Attributes** — top 20 brands, top 20 colours, size distribution, Pearson correlation heatmap

---

## Page 2 — Machine Learning

### Feature Engineering

| Column | Encoding |
|---|---|
| Brand (996 unique) | Frequency encoding |
| Color (140 unique) | Frequency encoding |
| Size (18 unique) | Label encoding |
| Category (34 unique) | One-hot encoding (34 binary columns) |
| Availability | Label encoding (used as regression feature) |

### Task 1 — Availability Classification (6 classes)

Features used: `Price`, `Stock`, `Brand_freq`, `Color_freq`, `Size_encoded`, `Cat_*` (34 columns)

| Model | Accuracy | F1 (Weighted) |
|---|---|---|
| Logistic Regression | ~16.5% | ~15.6% |
| Random Forest | ~15.0% | ~14.6% |
| Gradient Boosting | ~18.0% | ~17.4% |

> Low accuracy is expected — the dataset is synthetic and availability is not correlated with the other features. The pipeline and visualisations are the deliverable.

### Task 2 — Price Regression (USD)

Features used: `Stock`, `Brand_freq`, `Color_freq`, `Size_encoded`, `Availability_encoded`, `Cat_*`

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Ridge Regression | ~290 | ~250 | ~0.00 |
| Random Forest | ~292 | ~252 | ~-0.01 |
| Gradient Boosting | ~298 | ~256 | ~-0.05 |

### Live Prediction Form

Select category, brand, colour, size, price, and stock to get an instant **predicted availability** with class probabilities, plus a **predicted price**.

---

## Page 3 — AI Product Assistant

A conversational agent that answers natural-language questions about the product catalogue.

### Architecture

```
User question
     │
     ▼
 agent_node (Groq llama-3.3-70b-versatile)
     │
     ├── tool call? ──► tools_node (FAISS semantic search)
     │                        │
     │                        └──► agent_node (loop)
     │
     └── final answer ──► User
```

### Key components

| Component | Detail |
|---|---|
| LLM | Groq `llama-3.3-70b-versatile` |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (384-dim, CPU) |
| Vector store | FAISS (1 000 product documents) |
| Retrieval | Top-6 semantic matches per query |
| Orchestration | LangGraph `StateGraph` with `MemorySaver` |
| Memory | Per-session multi-turn via `thread_id` |

### Example questions

- *"What laptops are currently in stock?"*
- *"Find blue products in the clothing category under $200."*
- *"Which fitness equipment brands do you carry?"*
- *"Are there any discontinued smartphones?"*
- *"Recommend a kitchen appliance under $300."*

### PII Handling

The RAG vector store uses `products_rag_subset.csv` — a derived file with **EAN barcodes** and **Internal IDs** stripped out, reducing unnecessary identifier exposure.

---

## Configuration

All tuneable settings are in [config.py](config.py):

```python
GROQ_MODEL      = "llama-3.3-70b-versatile"   # Swap to any Groq-supported model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"          # HuggingFace embedding model
TEST_SIZE       = 0.20                          # ML train/test split ratio
N_ESTIMATORS    = 100                          # Trees in RF / GB models
TOP_K_RETRIEVAL = 6                            # Products fetched per RAG query
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | [Gradio](https://gradio.app) 6.x |
| Visualisation | [Plotly](https://plotly.com/python/) |
| ML | [scikit-learn](https://scikit-learn.org) |
| LLM | [Groq](https://groq.com) via `langchain-groq` |
| Agent orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) |
| Vector store | [FAISS](https://faiss.ai) |
| Embeddings | [sentence-transformers](https://www.sbert.net) |
| Data | [pandas](https://pandas.pydata.org) / [numpy](https://numpy.org) |
