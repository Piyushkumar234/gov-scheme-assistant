# Gov Scheme Assistant (Agentic Hybrid RAG)

Multilingual (Hindi, Hinglish, and English) voice-and-text assistant that answers eligibility, benefit, and document questions from official Indian government scheme PDFs with page-level inline citations.

## Architecture

```mermaid
flowchart LR
    A[User Text / Voice] --> B[Gemini Audio Transcription]
    B --> C[LangGraph Query Rewriter + 6-Turn Memory]
    C --> D[Hybrid Retrieval: BGE-M3 Vector + Keyword Overlap]
    D --> E[Chroma Persistent Vector Store]
    E --> F[Grounded Answer + ASK/ANSWER Mode + Citation Check]
```

## Key Features
- **Multilingual Hybrid RAG**: Combines `BAAI/bge-m3` dense embeddings (`0.7` weight) with keyword overlap (`0.3` weight) over `PyMuPDF` page chunks stored in local `Chroma`.
- **Multi-turn LangGraph Workflow**: Rewrites follow-up Hinglish/Hindi queries using the last 6 conversation turns and asks clarifying questions (`MODE: ASK`) when eligibility details are missing.
- **Built-in Voice Input**: Uses Streamlit `st.chat_input(accept_audio=True)` at `16000 Hz` with Gemini inline audio transcription.
- **Live PDF Management**: Upload, index, and delete individual PDFs (along with their Chroma chunks) directly from the sidebar.
- **Automated RAG Evaluation (`eval.py`)**: Checks Hit@5, MRR@5, expected fact coverage, retrieved-context citation validity, PDF page-text grounding, and out-of-scope abstention.

## Benchmark Results (`eval.py` v2, 12 test cases)

Measured on `pm_kisan_guidelines.pdf` and `ayushman_70_plus.pdf`:

| Metric | Result |
| :--- | :--- |
| Retrieval Hit@5 | `100.0%` |
| MRR@5 | `1.0` |
| Expected Term Match | `100.0%` |
| Citation In-Context | `100.0%` (22 citations checked) |
| Citation Page-Supported | `100.0%` |
| Abstention Rate | `50.0%` |
| Avg Latency | `7.42s` |

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # add GEMINI_API_KEY
python ingest.py
python -m streamlit run app.py
```

Run the benchmark suite:

```bash
python eval.py
```
