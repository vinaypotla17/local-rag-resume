import os
from pathlib import Path
import shutil
import streamlit as st

# Quiet tokenizer warning
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.chat_models import ChatOllama
from langchain.chains import ConversationalRetrievalChain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader


BASE_DIR = Path(__file__).parent
DATA_ROOT = BASE_DIR / "data"          # now holds subfolders per profile
INDEX_ROOT = BASE_DIR / ".chroma"      # now holds subfolders per profile
DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_K = 4

def set_pending_query(q: str):
    # called by button on_click
    st.session_state.pending_query = q

def next_turn():
    st.session_state.turn = st.session_state.get("turn", 0) + 1

def suggest_followups(llm, question: str, answer: str, max_suggestions: int = 3):
    """
    Ask the LLM to propose concise, resume-relevant follow-up questions.
    Returns a list of up to `max_suggestions` strings.
    """
    prompt = f"""
You help a user explore their resume via Q&A.
Given the user's question and the assistant's answer, suggest {max_suggestions} concise follow-up questions
that deepen the topic. Keep each <= 12 words, specific to resume context (skills, projects, impact, metrics, tools),
and non-redundant. Output one question per line, no numbering or extra text.

Question: {question}
Answer: {answer}
"""
    resp = llm.invoke(prompt)
    text = getattr(resp, "content", str(resp)) or ""
    # Clean to top N unique non-empty lines
    lines = [l.strip("•- ").strip() for l in text.splitlines() if l.strip()]
    out = []
    for l in lines:
        if l and l not in out:
            out.append(l)
        if len(out) >= max_suggestions:
            break
    return out

def list_profiles():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    # profiles are subfolders under data/
    return sorted([p.name for p in DATA_ROOT.iterdir() if p.is_dir()]) or ["default"]

def profile_paths(profile: str):
    data_dir = DATA_ROOT / profile
    index_dir = INDEX_ROOT / profile
    data_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, index_dir

def make_snippet(text: str, query: str, max_len: int = 320) -> str:
    if not text:
        return ""
    import re
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9_]+", query) if len(w) >= 3]
    hay = text.strip()
    hay_lower = hay.lower()
    hit = None
    for w in words:
        i = hay_lower.find(w)
        if i != -1:
            hit = i
            break
    start = 0 if hit is None else max(0, hit - max_len // 2)
    end = min(len(hay), start + max_len)
    snippet = hay[start:end].replace("\n", " ").strip()
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(hay) else ""
    return f"{prefix}{snippet}{suffix}"


def save_uploads(files, profile: str):
    data_dir, _ = profile_paths(profile)
    saved = []
    for f in files or []:
        suffix = Path(f.name).suffix.lower()
        if suffix not in {".pdf", ".txt"}:
            continue
        target = data_dir / Path(f.name).name
        with open(target, "wb") as out:
            out.write(f.read())
        saved.append(target.name)
    return saved

def load_docs_from_data(profile: str):
    data_dir, _ = profile_paths(profile)
    docs = []
    for p in data_dir.glob("*"):
        try:
            if p.suffix.lower() == ".pdf":
                docs.extend(PyPDFLoader(str(p)).load())
            elif p.suffix.lower() == ".txt":
                docs.extend(TextLoader(str(p), encoding="utf-8").load())
        except Exception as e:
            st.warning(f"Skipping {p.name}: {e}")
    return docs

def rebuild_index(profile: str, embeddings_model: str = "all-MiniLM-L6-v2",
                  chunk_size=600, chunk_overlap=100):
    from chromadb import PersistentClient
    _, index_dir = profile_paths(profile)

    # clear previous index for this profile
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    docs = load_docs_from_data(profile)
    if not docs:
        st.error(f"No files found in ./data/{profile}. Upload PDFs or TXT files first.")
        return False

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name=embeddings_model)
    client = PersistentClient(path=str(index_dir))

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        client=client,
        collection_name=f"docs_{profile}",
        persist_directory=str(index_dir),
    )
    return True

@st.cache_resource(show_spinner=False)
def make_retriever(profile: str, k: int, search_type: str,
                   embeddings_model: str = "all-MiniLM-L6-v2"):
    from chromadb import PersistentClient
    _, index_dir = profile_paths(profile)
    embeddings = HuggingFaceEmbeddings(model_name=embeddings_model)
    client = PersistentClient(path=str(index_dir))
    try:
        vs = Chroma(
            client=client,
            collection_name=f"docs_{profile}",
            persist_directory=str(index_dir),
            embedding_function=embeddings,
        )
    except KeyError as e:
        # likely legacy config without "_type"
        shutil.rmtree(index_dir, ignore_errors=True)
        index_dir.mkdir(parents=True, exist_ok=True)
        # tell the user to rebuild
        raise RuntimeError(
            f"Index for profile '{profile}' was created with an older Chroma. "
            f"Please click **Rebuild index** in the sidebar and try again."
        ) from e
    return vs.as_retriever(search_type=search_type, search_kwargs={"k": k})

@st.cache_resource(show_spinner=False)
def make_llm(model_name: str, temperature: float = 0.0):
    return ChatOllama(model=model_name, temperature=temperature)

def ensure_index(profile: str):
    _, index_dir = profile_paths(profile)
    db_file = index_dir / "chroma.sqlite3"
    if not db_file.exists():
        st.info(f"No vector index for profile **{profile}**. Upload files and click **Rebuild index**.")
        return False
    return True

def clear_caches():
    make_retriever.clear()
    make_llm.clear()

def main():
    st.set_page_config(page_title="Local RAG Chat", page_icon="💬", layout="wide")
    st.title("💬 Local RAG Chat")
    st.caption("HuggingFace Embeddings + Chroma + Ollama (all local)")

    with st.sidebar:
        st.subheader("Profile")
        profiles = list_profiles()
        # choose existing or type a new one
        col1, col2 = st.columns([2, 1])
        with col1:
            active_profile = st.selectbox("Select profile", profiles, index=0, key="profile_select")
        with col2:
            new_profile = st.text_input("New", placeholder="e.g., senior")
        # create/switch to new profile name when provided
        if new_profile:
            active_profile = new_profile.strip()
            st.session_state["profile_select"] = active_profile  # reflect in selectbox next rerun
        st.caption(f"Using data: `data/{active_profile}` • index: `.chroma/{active_profile}`")

        st.subheader("Settings")
        model = st.selectbox("LLM (Ollama)", ["llama3.1:8b", "phi3:mini", "mistral"], index=0)
        k = st.slider("Top-K chunks", 2, 8, DEFAULT_K, 1)
        search_type = st.radio("Retriever mode", ["similarity", "mmr"], index=0)
        st.markdown("---")

        st.subheader("Upload & Rebuild")
        uploads = st.file_uploader("Add PDFs or TXT files", type=["pdf", "txt"], accept_multiple_files=True)
        if st.button("Save uploads"):
            saved = save_uploads(uploads, active_profile)
            if saved:
                st.success(f"Saved to `{active_profile}`: {', '.join(saved)}")
            else:
                st.info("No valid files to save (PDF/TXT only).")

        if st.button("Rebuild index"):
            with st.spinner(f"Building index for profile '{active_profile}'…"):
                ok = rebuild_index(active_profile)
            if ok:
                clear_caches()
                st.success(f"Index rebuilt for `{active_profile}`.")

        if st.button("Clear index"):
            _, idx_dir = profile_paths(active_profile)
            if idx_dir.exists():
                shutil.rmtree(idx_dir)
            clear_caches()
            st.success(f"Cleared index for `{active_profile}`.")

        st.markdown("---")
        st.caption("Tip: create multiple profiles to switch between resumes.")

    # stop early if no index for selected profile
    if not ensure_index(active_profile):
        st.stop()

    retriever = make_retriever(profile=active_profile, k=k, search_type=search_type)
    llm = make_llm(model)
    crc = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        verbose=False,
    )

    # state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "history" not in st.session_state:
        st.session_state.history = []
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None
    if "turn" not in st.session_state:
        st.session_state.turn = 0

    # history UI
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("Show sources"):
                    for i, d in enumerate(msg["sources"], 1):
                        m = d.metadata or {}
                        source = m.get("source", "unknown")
                        page = m.get("page", "?")
                        snippet = make_snippet(d.page_content, msg.get("query",""), max_len=320)
                        st.markdown(f"**{i}.** `{source}` (page {page})")
                        st.write(snippet)

    # If user clicked a suggested follow-up, consume it as the next query immediately
    q = None
    if st.session_state.get("pending_query"):
        q = st.session_state.pending_query
        st.session_state.pending_query = None
    else:
        # Normal input
        q = st.chat_input("Ask a question about your documents…")

    if q:
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.write(q)

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                result = crc.invoke({"question": q, "chat_history": st.session_state.history})
                answer = (result.get("answer") or "").strip()
                sources = result.get("source_documents") or []
                st.write(answer)
                # Generate follow-up suggestions
                suggestions = suggest_followups(llm, q, answer)

                # Render sources (you already have this)
                if sources:
                    with st.expander("Show sources"):
                        for i, d in enumerate(sources, 1):
                            m = d.metadata or {}
                            source = m.get("source", "unknown")
                            page = m.get("page", "?")
                            snippet = make_snippet(d.page_content, q, max_len=320)
                            st.markdown(f"**{i}.** `{source}` (page {page})")
                            st.write(snippet)

                # Render clickable follow-ups
                if suggestions:
                    st.markdown("**Suggested follow-ups:**")
                    cols = st.columns(len(suggestions))
                    for i, s in enumerate(suggestions):
                        # stable, unique key per turn and suggestion index
                        key = f"suggest_btn_{st.session_state.turn}_{i}"
                        if cols[i].button(f"💡 {s}", key=key, on_click=set_pending_query, args=(s,)):
                            # We set state via callback; trigger immediate rerun to process it
                            st.rerun()

        st.session_state.history.append((q, answer))
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "query": q,
                "suggestions": suggestions,
            }
        )
        next_turn()


if __name__ == "__main__":
    main()
