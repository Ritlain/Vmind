import os
import streamlit as st
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Define the persistent directory for the vector database
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..'))
PERSIST_DIRECTORY = os.path.join(PROJECT_ROOT, "data", "chroma_db")
CHROMA_PATH = PERSIST_DIRECTORY  # alias — llm_chain.py tarafından import edilir

@st.cache_resource
def get_embeddings():
    """Initialize HuggingFace embeddings once and cache for the entire session."""
    print("[CACHE] Loading embedding model...")
    return HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")

def get_embeddings_direct():
    """Cache'siz embedding — run_map_reduce_summary için direkt kullanım."""
    return HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_resource
def get_vector_store():
    """Load Chroma vector store once and cache it. Returns None if DB doesn't exist."""
    embeddings = get_embeddings()
    if os.path.exists(PERSIST_DIRECTORY):
        print("[CACHE] Loading Chroma vector store...")
        return Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=embeddings
        )
    return None

def add_to_vector_store(documents: List[Document], file_hash: str):
    """Add documents to the Chroma vector store unless the hash already exists."""
    embeddings = get_embeddings()
    
    # Initialize or get existing store
    vector_store = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    
    # Check if this file_hash already exists
    # Chroma's .get() method allows filtering by metadata
    try:
        existing = vector_store.get(where={"file_hash": file_hash})
        if existing and existing.get("ids") and len(existing["ids"]) > 0:
            print(f"Document with hash {file_hash} already exists. Skipping insertion.")
            return False, vector_store
    except Exception as e:
        print(f"Warning during deduplication check: {e}")

    print(f"Adding {len(documents)} new documents to ChromaDB...")
    vector_store.add_documents(documents=documents)
    print("Documents successfully added to Chroma.")
    return True, vector_store

def get_all_sources() -> list[str]:
    """
    Retrieve all unique 'source' filenames stored in ChromaDB metadata.
    Does NOT perform any embedding or LLM call — purely a metadata scan.
    Returns a sorted list of unique source names.
    """
    if not os.path.exists(PERSIST_DIRECTORY):
        return []
    embeddings = get_embeddings()
    store = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
    result = store.get(include=["metadatas"])
    sources = {m.get("source", "Bilinmeyen") for m in result.get("metadatas", []) if m}
    return sorted(sources)

if __name__ == "__main__":
    get_embeddings()
    print("Vector Store initialized.")
