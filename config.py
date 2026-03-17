"""
config.py — Central configuration for the Product Analytics & AI Assistant app
===============================================================================
All tunable knobs live here. Import this module wherever settings are needed
instead of scattering os.getenv() calls throughout the codebase.
"""

import os
from dotenv import load_dotenv

# Load variables from .env file (if it exists) before reading os.environ
load_dotenv()

# ─────────────────────────── API Keys ────────────────────────────────────────
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

if not GROQ_API_KEY:
    raise EnvironmentError(
        "GROQ_API_KEY is not set. "
        "Add it to your .env file or set it as an environment variable."
    )

# ─────────────────────────── Model Selection ─────────────────────────────────
# Groq LLM used by the RAG agent (conversational reasoning)
GROQ_MODEL: str = "llama-3.3-70b-versatile"

# HuggingFace sentence-transformer model for creating product embeddings.
# 'all-MiniLM-L6-v2' is small (~80 MB), fast, and produces quality embeddings.
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

# ─────────────────────────── File Paths ──────────────────────────────────────
# Root directory = the folder containing this config.py file
_BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))

# Original raw dataset
RAW_CSV_PATH: str = os.path.join(_BASE_DIR, "products-1000.csv")

# PII-removed subset used for the RAG vector store
# (EAN barcodes and Internal IDs are stripped)
RAG_CSV_PATH: str = os.path.join(_BASE_DIR, "products_rag_subset.csv")

# ─────────────────────────── ML Hyper-parameters ────────────────────────────
TEST_SIZE: float = 0.20       # 20 % held out for evaluation
RANDOM_STATE: int = 42        # Reproducibility seed
N_ESTIMATORS: int = 100       # Trees in Random Forest / Gradient Boosting

# ─────────────────────────── RAG Retrieval ───────────────────────────────────
TOP_K_RETRIEVAL: int = 6      # Number of products fetched per semantic query

# ─────────────────────────── App Display ─────────────────────────────────────
APP_TITLE: str = "Product Analytics & AI Assistant"
APP_DESCRIPTION: str = (
    "Comprehensive analysis of 1 000 product records — "
    "interactive EDA, ML models, and a Groq-powered RAG chatbot."
)
