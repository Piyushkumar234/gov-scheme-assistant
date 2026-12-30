import os
from pathlib import Path
import chromadb
import pymupdf as fitz
from sentence_transformers import SentenceTransformer

PDF_DIR = Path("data/pdfs")
DB_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION_NAME = "gov_schemes"
EMBED_MODEL = "BAAI/bge-m3"


def chunk_text(text: str, chunk_size: int = 350, overlap: int = 60) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        piece = " ".join(words[i : i + chunk_size]).strip()
        if len(piece) > 40:
            chunks.append(piece)
    return chunks


def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL)


def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def index_pdf(pdf_path: Path, embedder=None, collection=None) -> int:
    embedder = embedder or get_embedder()
    collection = collection or get_collection()

    doc = fitz.open(pdf_path)
    ids, texts, metadatas = [], [], []

    for page_index, page in enumerate(doc, start=1):
        raw_text = page.get_text("text")
        for chunk_idx, chunk in enumerate(chunk_text(raw_text)):
            chunk_id = f"{pdf_path.stem}_p{page_index}_c{chunk_idx}"
            ids.append(chunk_id)
            texts.append(chunk)
            metadatas.append(
                {
                    "source": pdf_path.name,
                    "page": page_index,
                }
            )

    doc.close()
    if not texts:
        return 0

    embeddings = embedder.encode(texts, normalize_embeddings=True).tolist()
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(texts)


def index_all_pdfs() -> int:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print("data/pdfs/ me koi PDF nahi mili.")
        return 0

    embedder = get_embedder()
    collection = get_collection()
    total = 0
    for pdf in pdfs:
        added = index_pdf(pdf, embedder=embedder, collection=collection)
        print(f"Indexed {pdf.name}: {added} chunks")
        total += added
    return total


if __name__ == "__main__":
    total_chunks = index_all_pdfs()
    print(f"Total indexed chunks: {total_chunks}")
