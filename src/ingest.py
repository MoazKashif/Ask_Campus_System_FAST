"""Chunk the scraped corpus, embed it and persist it in a local ChromaDB.

- Chunking: ~300 tokens with 50-token overlap using tiktoken (cl100k_base).
- Embeddings: sentence-transformers/all-MiniLM-L6-v2 (via langchain-huggingface).
- Vector store: persistent Chroma collection in ./chroma_db (cosine distance).
- Metadata preserved per chunk: doc_id, title, source, date (+ chunk_index).

Usage:
    python -m src.ingest
    python -m src.ingest --input data/raw_docs.jsonl --chunk-size 300 --overlap 50
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import chromadb
import tiktoken
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "lhr_nuces_docs"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedder() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    return get_embedder().embed_documents(texts)


def embed_query(query: str) -> list[float]:
    return get_embedder().embed_query(query)


def get_client(persist_dir: str = CHROMA_DIR):
    return chromadb.PersistentClient(path=persist_dir)


def get_collection(persist_dir: str = CHROMA_DIR):
    """Open the existing collection (used by the agents at query time)."""
    client = get_client(persist_dir)
    try:
        return client.get_collection(COLLECTION_NAME)
    except Exception as exc:  # noqa: BLE001 - Chroma raises several backend-specific errors
        raise RuntimeError(
            f"Chroma collection '{COLLECTION_NAME}' was not found in {persist_dir}. "
            "Run `python -m src.ingest` first to build it from data/raw_docs.jsonl."
        ) from exc


def chunk_text(text: str, encoder: tiktoken.Encoding, chunk_size: int = 300,
               overlap: int = 50) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    tokens = encoder.encode(text)
    if not tokens:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(tokens), step):
        window = tokens[start:start + chunk_size]
        piece = encoder.decode(window).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(tokens):
            break
    return chunks


def load_docs(path: Path) -> list[dict]:
    docs = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def ingest(input_path: str = "data/raw_docs.jsonl", persist_dir: str = CHROMA_DIR,
           chunk_size: int = 300, overlap: int = 50, batch_size: int = 128,
           reset: bool = True) -> int:
    docs = load_docs(Path(input_path))
    if not docs:
        raise SystemExit(f"No documents found in {input_path}. Run `python -m src.scraper` first.")

    encoder = tiktoken.get_encoding("cl100k_base")
    client = get_client(persist_dir)
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    ids, documents, metadatas, embed_inputs = [], [], [], []
    for doc in docs:
        for idx, chunk in enumerate(chunk_text(doc["text"], encoder, chunk_size, overlap)):
            ids.append(f"{doc['doc_id']}::{idx}")
            documents.append(chunk)
            embed_inputs.append(f"{doc['title']}\n{chunk}")
            metadatas.append({
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "source": doc["source"],
                "date": doc.get("date", ""),
                "chunk_index": idx,
            })

    total = len(ids)
    print(f"Embedding {total} chunks from {len(docs)} documents ...")
    for start in range(0, total, batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embed_texts(embed_inputs[start:end]),
        )
        print(f"  stored {min(end, total)}/{total}")
    print(f"Done. Collection '{COLLECTION_NAME}' holds {collection.count()} chunks in {persist_dir}")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw_docs.jsonl into ChromaDB")
    parser.add_argument("--input", default="data/raw_docs.jsonl")
    parser.add_argument("--persist-dir", default=CHROMA_DIR)
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--no-reset", action="store_true",
                        help="Append to the existing collection instead of rebuilding it")
    args = parser.parse_args()
    ingest(args.input, args.persist_dir, args.chunk_size, args.overlap,
           reset=not args.no_reset)


if __name__ == "__main__":
    main()
