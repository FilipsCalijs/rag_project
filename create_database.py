# create_database.py

from pathlib import Path
import shutil
import os
from dotenv import load_dotenv
import openai

from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# Загружаем переменные окружения из .env
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

CHROMA_PATH = "chroma"

def generate_data_store(data_path: str):
    data_path_obj = Path(data_path)
    if not data_path_obj.exists() or not data_path_obj.is_dir():
        raise ValueError(f"Data path {data_path} does not exist or is not a directory")

    # Загружаем документы с разными расширениями
    loader_md = DirectoryLoader(str(data_path_obj), glob="*.md")
    loader_txt = DirectoryLoader(str(data_path_obj), glob="*.txt")
    loader_pdf = DirectoryLoader(str(data_path_obj), glob="*.pdf")

    documents_md = loader_md.load()
    documents_txt = loader_txt.load()
    documents_pdf = loader_pdf.load()

    documents = documents_md + documents_txt + documents_pdf

    if not documents:
        raise ValueError(f"No documents found in {data_path}")

    # Делим на чанки с overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)

    # Примерная оценка токенов — считаем по длине символов (примерно 4 символа на токен)
    total_chars = sum(len(chunk.page_content) for chunk in chunks)
    est_tokens = total_chars // 4

    # Удаляем старую базу Chroma, если она есть
    if Path(CHROMA_PATH).exists():
        shutil.rmtree(CHROMA_PATH)

    # Создаем и сохраняем новый индекс
    embedding_function = OpenAIEmbeddings()
    db = Chroma.from_documents(
        chunks,
        embedding_function,
        persist_directory=CHROMA_PATH,
    )
    db.persist()

    print(f"Loaded {len(documents)} documents")
    print(f"Split into {len(chunks)} chunks")
    print(f"Estimated tokens: {est_tokens}")
    print(f"Saved index to {CHROMA_PATH}")

    return len(documents), len(chunks), est_tokens


if __name__ == "__main__":
    # Запуск из командной строки индексирует из дефолтной папки data/books
    docs, chunks, tokens = generate_data_store("data/books")
    print(f"Docs: {docs}, Chunks: {chunks}, Tokens: {tokens}")
