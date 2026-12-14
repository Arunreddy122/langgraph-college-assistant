"""Ingest PDF documents from the data folder into Chroma using Gemini embeddings."""

import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import Settings, get_settings

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 100


def make_chunk_id(source: str, page: int, chunk_index: int, content: str) -> str:
    """Create a deterministic SHA-256 ID for a chunk so re-runs stay idempotent."""
    payload = f"{source}\0{page}\0{chunk_index}\0{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_pdf_pages(pdf_path: Path, data_dir: Path) -> list[Document]:
    """Extract non-empty pages from a PDF with file name and 1-based page metadata."""
    reader = PdfReader(str(pdf_path))
    rel_source = pdf_path.relative_to(data_dir).as_posix()
    pages: list[Document] = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        pages.append(
            Document(
                page_content=text,
                metadata={
                    "file_name": pdf_path.name,
                    "source": rel_source,
                    "page": page_num,
                },
            )
        )
    return pages


def split_pages(pages: list[Document]) -> tuple[list[Document], list[str]]:
    """Split PDF page documents into chunks and compute deterministic IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    raw_chunks = splitter.split_documents(pages)

    chunks: list[Document] = []
    chunk_ids: list[str] = []
    per_page_counts: dict[tuple[str, int], int] = {}

    for chunk in raw_chunks:
        source = str(chunk.metadata["source"])
        page = int(chunk.metadata["page"])
        key = (source, page)
        chunk_idx = per_page_counts.get(key, 0)
        per_page_counts[key] = chunk_idx + 1

        chunk.metadata["chunk_index"] = chunk_idx
        chunks.append(chunk)
        chunk_ids.append(make_chunk_id(source, page, chunk_idx, chunk.page_content))

    return chunks, chunk_ids


def build_vector_store(settings: Settings) -> Chroma:
    """Create the Chroma vector store backed by Gemini embeddings."""
    if not settings.google_api_key:
        raise ValueError(
            "Missing GOOGLE_API_KEY in .env. Copy .env.example to .env and add your Gemini API key."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.google_api_key,
    )
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_db_dir),
    )


def ingest_pdfs(settings: Settings | None = None) -> dict[str, int]:
    """Read PDFs from data/, chunk them, and store unique chunks in Chroma."""
    cfg = settings or get_settings()
    if not cfg.data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {cfg.data_dir}. Create it and add PDF files."
        )

    pdf_files = sorted(cfg.data_dir.rglob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {cfg.data_dir}.")

    pages: list[Document] = []
    for pdf_path in pdf_files:
        pages.extend(load_pdf_pages(pdf_path, cfg.data_dir))

    chunks, chunk_ids = split_pages(pages)
    vector_store = build_vector_store(cfg)

    if not chunks:
        return {
            "pdf_files": len(pdf_files),
            "pages": len(pages),
            "chunks_parsed": 0,
            "chunks_added": 0,
            "total_chunks_in_chroma": vector_store._collection.count(),
        }

    existing_ids: set[str] = set()
    for start in range(0, len(chunk_ids), EMBED_BATCH_SIZE):
        batch_ids = chunk_ids[start : start + EMBED_BATCH_SIZE]
        existing = vector_store.get(ids=batch_ids, include=[])
        existing_ids.update(existing.get("ids", []))

    new_docs: list[Document] = []
    new_ids: list[str] = []
    for doc, doc_id in zip(chunks, chunk_ids):
        if doc_id not in existing_ids:
            new_docs.append(doc)
            new_ids.append(doc_id)

    for start in range(0, len(new_docs), EMBED_BATCH_SIZE):
        end = start + EMBED_BATCH_SIZE
        vector_store.add_documents(documents=new_docs[start:end], ids=new_ids[start:end])

    total_count = vector_store._collection.count()
    return {
        "pdf_files": len(pdf_files),
        "pages": len(pages),
        "chunks_parsed": len(chunks),
        "chunks_added": len(new_docs),
        "total_chunks_in_chroma": total_count,
    }


def main() -> None:
    """Run PDF ingestion and print the resulting chunk counts."""
    stats = ingest_pdfs()
    print(f"PDF files processed: {stats['pdf_files']}")
    print(f"Non-empty pages loaded: {stats['pages']}")
    print(f"Chunks parsed: {stats['chunks_parsed']}")
    print(f"New chunks added: {stats['chunks_added']}")
    print(f"Total chunks in Chroma: {stats['total_chunks_in_chroma']}")


if __name__ == "__main__":
    main()
