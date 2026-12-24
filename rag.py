"""RAG-поиск по локальным документам из папки docs."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"

_embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)
_vectorstore = Chroma(
    collection_name="docs",
    persist_directory=str(CHROMA_DIR),
    embedding_function=_embeddings,
)


def build_index() -> int:
    """Разбить docs/*.txt на чанки и сохранить эмбеддинги в Chroma."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for chunk in splitter.split_text(text):
            docs.append(
                {
                    "page_content": chunk,
                    "metadata": {"source": path.name},
                }
            )
    if docs:
        from langchain_core.documents import Document

        _vectorstore.add_documents(
            [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in docs]
        )
    return len(docs)


if _vectorstore._collection.count() == 0:
    build_index()


def search(query: str, k: int = 3) -> str:
    """Вернуть k наиболее релевантных фрагментов с именем файла-источника."""
    results = _vectorstore.similarity_search(query, k=k)
    if not results:
        return "Ничего не найдено в документах."
    return "\n\n".join(
        f"[{doc.metadata.get('source', 'unknown')}] {doc.page_content}" for doc in results
    )
