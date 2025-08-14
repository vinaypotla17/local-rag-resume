import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = Path(__file__).parent / ".chroma"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

def find_files(folder: Path) -> List[Path]:
    exts = {".pdf", ".txt"}
    return [p for p in folder.glob("*") if p.suffix.lower() in exts]

def load_docs(files: List[Path]):
    docs = []
    for f in files:
        try:
            if f.suffix.lower() == ".pdf":
                docs.extend(PyPDFLoader(str(f)).load())
            else:
                docs.extend(TextLoader(str(f), encoding="utf-8").load())
        except Exception as e:
            print(f"[WARN] Skipping {f.name}: {e}")
    return docs

def main():
    load_dotenv()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = find_files(DATA_DIR)
    if not files:
        print(f"[ERROR] No files in {DATA_DIR}. Add .pdf or .txt and re-run.")
        return

    print(f"[INFO] Found files: {[f.name for f in files]}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    raw = load_docs(files)
    chunks = splitter.split_documents(raw)
    print(f"[INFO] Split into {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vs = Chroma.from_documents(chunks, embeddings, persist_directory=str(CHROMA_DIR))
    vs.persist()
    print(f"[SUCCESS] DB at {CHROMA_DIR}")

if __name__ == "__main__":
    main()
