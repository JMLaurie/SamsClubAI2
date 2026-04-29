"""
phase4/vector_store.py – FAISS vector store build/load/search
using sentence-transformers embeddings.
"""
import os
import pickle
from pathlib import Path
import pandas as pd

STORE_DIR = Path(__file__).parent.parent.parent / "outputs" / "vector_store"
INDEX_FILE = STORE_DIR / "faiss_index.pkl"
DOCS_FILE  = STORE_DIR / "docs.pkl"


def _get_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def build_store(df: pd.DataFrame):
    """Build a FAISS vector store from the dataframe and save to disk."""
    from langchain_community.vectorstores import FAISS
    from langchain.schema import Document
    from src.phase3.context_summarizer import df_to_texts

    STORE_DIR.mkdir(parents=True, exist_ok=True)
    texts = df_to_texts(df)
    docs  = [Document(page_content=t) for t in texts]

    embeddings = _get_embeddings()
    store = FAISS.from_documents(docs, embeddings)
    store.save_local(str(STORE_DIR))
    return store


def load_store():
    """Load an existing FAISS vector store from disk."""
    from langchain_community.vectorstores import FAISS
    if not (STORE_DIR / "index.faiss").exists():
        return None
    embeddings = _get_embeddings()
    return FAISS.load_local(str(STORE_DIR), embeddings,
                            allow_dangerous_deserialization=True)


def rebuild_store(df: pd.DataFrame):
    """Delete existing store and rebuild from scratch."""
    import shutil
    if STORE_DIR.exists():
        shutil.rmtree(STORE_DIR)
    return build_store(df)


def search(query: str, k: int = 5):
    """Search the vector store for top-k relevant documents."""
    store = load_store()
    if store is None:
        return []
    return store.similarity_search(query, k=k)
