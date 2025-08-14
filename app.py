import os
from pathlib import Path

# Quiet the tokenizers parallelism warning (optional)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.chat_models import ChatOllama
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate

# ---------------- Config ----------------
BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / ".chroma"
TOP_K = 4
OLLAMA_MODEL = "llama3.1:8b"
TEMPERATURE = 0.0
# ----------------------------------------

def make_snippet(text: str, query: str, max_len: int = 320) -> str:
    """
    Return a short excerpt from text around the first query keyword match.
    Falls back to the start of the chunk if nothing matches.
    """
    if not text:
        return ""
    # pick simple keywords from the query
    import re
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9_]+", query) if len(w) >= 3]
    hay = text.strip()
    hay_lower = hay.lower()

    # find first hit
    hit = None
    for w in words:
        i = hay_lower.find(w)
        if i != -1:
            hit = i
            break

    if hit is None:
        start = 0
    else:
        start = max(0, hit - max_len // 2)

    end = min(len(hay), start + max_len)
    snippet = hay[start:end].replace("\n", " ").strip()

    # add ellipses to show it's a slice
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(hay) else ""
    return f"{prefix}{snippet}{suffix}"

def main():
    if not CHROMA_DIR.exists():
        print("[ERROR] No index found. Run: python ingest.py")
        return

    # Local embeddings (free)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Vector store + retriever
    vectorstore = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K})

    # Grounding prompt (used by the combine-docs chain)
    prompt_template = """
You are a helpful assistant. Use ONLY the provided context to answer the question.
If the answer cannot be found in the context, say "I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
""".strip()
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    # Local LLM via Ollama
    llm = ChatOllama(model=OLLAMA_MODEL, temperature=TEMPERATURE)

    # Conversational RAG chain
    crc = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": prompt},
        verbose=False,
    )

    print("\nReady. Ask about ./data (type 'exit' to quit, 'new' to clear history).\n")
    chat_history = []  # list of (user, assistant) tuples

    while True:
        q = input("Your question: ").strip()
        if not q:
            continue
        if q.lower() == "exit":
            break
        if q.lower() == "new":
            chat_history.clear()
            print(" Chat history cleared.\n")
            continue

        result = crc.invoke({"question": q, "chat_history": chat_history})
        answer = result.get("answer", "")
        sources = result.get("source_documents", [])

        print("\nAnswer:\n", answer)
        if sources:
            print("\nSources:")
            for i, d in enumerate(sources, 1):
                meta = d.metadata or {}
                source = meta.get("source", "unknown")
                page = meta.get("page", "?")
                snippet = make_snippet(d.page_content, q, max_len=320)

                print(f"\n  {i}. {source} (page {page})")
                print(f"     └─ {snippet}")
        print()

        chat_history.append((q, answer))


if __name__ == "__main__":
    main()
