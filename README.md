# Local RAG Resume Chat (Streamlit + Chroma + Ollama/OpenAI)

Chat with your resume locally. Upload PDFs/TXT, build a vector index, retrieve Top-K chunks, and answer with a local LLM (Ollama) or OpenAI.  
Features: multi-profile indexes, source snippets, and automatic follow-up question suggestions.

---

## Requirements
- Python 3.11 (recommended)
- macOS/Linux/Windows
- (Local mode) [Ollama](https://ollama.com/) installed and a pulled model (e.g., `llama3.1:8b`)
- (Cloud mode) OpenAI API key if you switch provider in the UI

---

## Setup

```bash
# clone
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# python env
python -m venv .venv311
source .venv311/bin/activate        # macOS/Linux
# .venv311\Scripts\activate         # Windows

python -m pip install --upgrade pip
pip install -r requirements.txt
