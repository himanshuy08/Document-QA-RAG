
import os
import argparse
import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_docs"
EMBED_MODEL = "nomic-embed-text"  
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_pdfs(pdf_dir: str) -> list:
    docs = []
    pdf_paths = list(Path(pdf_dir).glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {pdf_dir}")
        return docs
    for path in pdf_paths:
        print(f"Loading: {path.name}")
        loader = PyPDFLoader(str(path))
        pages = loader.load()
        for page in pages:
            page.metadata["source"] = path.name
        docs.extend(pages)
        print(f"  -> {len(pages)} pages loaded")
    return docs


def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"\nTotal chunks after splitting: {len(chunks)}")
    return chunks


def embed_and_store(chunks: list):
    print(f"\nEmbedding with Ollama model: {EMBED_MODEL}")
    print("Make sure Ollama is running: ollama serve")
    print("Make sure model is pulled: ollama pull nomic-embed-text\n")

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # Build vectorstore
    start = time.time()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME
    )
    elapsed = time.time() - start
    print(f"Stored {len(chunks)} chunks in ChromaDB at '{CHROMA_DIR}'")
    print(f"Embedding time: {elapsed:.1f}s")
    return vectorstore


def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB")
    parser.add_argument("--pdf_dir", type=str, default="./docs", help="Directory containing PDFs")
    args = parser.parse_args()

    print("=== PDF Ingestion Pipeline ===\n")
    docs = load_pdfs(args.pdf_dir)
    if not docs:
        return
    chunks = split_documents(docs)
    embed_and_store(chunks)
    print("\nIngestion complete.")


if __name__ == "__main__":
    main()