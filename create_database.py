import json
from pathlib import Path
import os
import hashlib
from dotenv import load_dotenv
import openai
import shutil

from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

CHROMA_PATH = "chroma"
HASHES_FILE = "chunk_hashes.json"


def hash_chunk(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_existing_hashes():
    if os.path.exists(HASHES_FILE):
        with open(HASHES_FILE, "r") as f:
            return set(json.load(f))
    return set()


def save_hashes(hashes):
    with open(HASHES_FILE, "w") as f:
        json.dump(list(hashes), f)


def generate_data_store(data_path: str):
    data_path_obj = Path(data_path)
    if not data_path_obj.exists() or not data_path_obj.is_dir():
        raise ValueError(f"Data path {data_path} does not exist or is not a directory")

    loader_md = DirectoryLoader(str(data_path_obj), glob="*.md")
    loader_txt = DirectoryLoader(str(data_path_obj), glob="*.txt")
    loader_pdf = DirectoryLoader(str(data_path_obj), glob="*.pdf")

    documents = loader_md.load() + loader_txt.load() + loader_pdf.load()

    if not documents:
        raise ValueError(f"No documents found in {data_path}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)

    existing_hashes = load_existing_hashes()

    new_chunks = []
    new_hashes = set()
    for chunk in chunks:
        h = hash_chunk(chunk.page_content)
        if h not in existing_hashes:
            chunk.metadata["chunk_hash"] = h
            new_chunks.append(chunk)
            new_hashes.add(h)

    if not new_chunks:
        print("No new chunks to index.")
        return len(documents), 0, 0

    embedding_function = OpenAIEmbeddings()
    # Загружаем существующий индекс, если он есть
    if Path(CHROMA_PATH).exists():
        db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
        db.add_documents(new_chunks)
        # db.persist() не нужен, Chroma 0.4.x автосохраняет
    else:
        db = Chroma.from_documents(new_chunks, embedding_function, persist_directory=CHROMA_PATH)

    total_chars = sum(len(chunk.page_content) for chunk in new_chunks)
    est_tokens = total_chars // 4

    all_hashes = existing_hashes.union(new_hashes)
    save_hashes(all_hashes)

    print(f"Loaded {len(documents)} documents")
    print(f"Split into {len(chunks)} chunks")
    print(f"Indexed {len(new_chunks)} new chunks")
    print(f"Estimated tokens: {est_tokens}")

    return len(documents), len(new_chunks), est_tokens


if __name__ == "__main__":
    docs, chunks, tokens = generate_data_store("docs")
    print(f"Docs: {docs}, Chunks: {chunks}, Tokens: {tokens}")
