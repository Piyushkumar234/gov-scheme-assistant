import os
import re
import time
from typing import TypedDict
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langgraph.graph import END, START, StateGraph
from ingest import get_collection, get_embedder

load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
_embedder = None
_collection = None


def _resources():
    global _embedder, _collection
    if _embedder is None:
        _embedder = get_embedder()
    if _collection is None:
        _collection = get_collection()
    return _embedder, _collection


def ask_llm(prompt: str) -> str:
    resp = _client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
    )
    return (resp.text or "").strip()


def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
    prompt = (
        "Transcribe this spoken question accurately. Keep Hindi, English, or "
        "Hinglish words natural as spoken. Return ONLY the transcribed text."
    )
    resp = _client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            prompt,
        ],
    )
    return (resp.text or "").strip()


def format_history(history: list[dict], max_turns: int = 6) -> str:
    recent = history[-max_turns:]
    lines = []
    for item in recent:
        role = "User" if item.get("role") == "user" else "Assistant"
        content = str(item.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:400]}")
    return "\n".join(lines) if lines else "None"


class AgentState(TypedDict):
    question: str
    history: list[dict]
    rewritten_query: str
    docs: list[dict]
    mode: str
    final_answer: str
    latency_s: float


def rewrite_query(state: AgentState) -> dict:
    hist_text = format_history(state.get("history", []))
    prompt = f"""
Rewrite the user's latest message into a short, neutral search query to search
the uploaded PDF documents.
Rules:
- Fix typos or speech-to-text errors only when obvious from the message or history.
- Do NOT add words like "government scheme" or "eligibility" unless the user mentioned them.
- If the message is ambiguous (like "isme kya hai") and history does not specify which PDF,
  keep the user's own nouns and keywords as-is.
- Return ONLY the search query.

Conversation history:
{hist_text}

Latest message: {state['question']}
"""
    rewritten = ask_llm(prompt) or state["question"]
    return {"rewritten_query": rewritten}


def retrieve_docs(state: AgentState) -> dict:
    embedder, collection = _resources()
    if collection.count() == 0:
        return {"docs": []}

    q_vec = embedder.encode(
        [state["rewritten_query"]], normalize_embeddings=True
    ).tolist()
    n_candidates = min(10, collection.count())
    res = collection.query(
        query_embeddings=q_vec,
        n_results=n_candidates,
        include=["documents", "metadatas", "distances"],
    )

    q_tokens = set(re.findall(r"\w+", state["rewritten_query"].lower()))
    scored = []
    for text, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        d_tokens = set(re.findall(r"\w+", text.lower()))
        keyword_overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
        vector_score = 1.0 / (1.0 + float(dist))
        hybrid_score = 0.7 * vector_score + 0.3 * keyword_overlap
        scored.append(
            {
                "text": text,
                "source": meta.get("source", "unknown.pdf"),
                "page": meta.get("page", "?"),
                "score": round(hybrid_score, 4),
            }
        )

    scored.sort(key=lambda x: x["score"], reverse=True)
    return {"docs": scored[:5]}


def generate_and_verify(state: AgentState) -> dict:
    if not state["docs"]:
        return {
            "mode": "NO_DOCS",
            "final_answer": (
                "Abhi database me koi PDF indexed nahi hai. Sidebar se sarkari yojana "
                "PDF upload karein ya `data/pdfs/` me rakhkar `python ingest.py` chalayein."
            ),
        }

    hist_text = format_history(state.get("history", []))
    context = "\n\n".join(
        f"[{d['source']} - Page {d['page']}]\n{d['text']}" for d in state["docs"]
    )
    prompt = f"""
You are a grounded government scheme eligibility assistant.
Match the user's language (Hinglish, Hindi, or English) in simple, easy bullet points.

First line MUST be exactly one tag:
MODE: ASK   (only if eligibility strictly depends on missing user details not in history)
MODE: ANSWER (if excerpts answer the question directly, or to clearly state it is not in the PDF)

Rules:
- Use ONLY facts explicitly written in the PDF excerpts below. Never invent amounts, dates, or age limits.
- Every factual claim in ANSWER mode MUST end with an inline citation like [file.pdf, Page X].
- In ASK mode, ask only 2-3 short, practical questions needed to check eligibility.
- If the excerpts do not contain the answer at all, begin the response with: "Ye jankari uploaded PDF me nahi hai."
- Before outputting, double-check that every number and citation matches the excerpts verbatim.
- If the user says "isme" or asks an unclear question without naming which loaded PDF they mean, ask which PDF they want to check instead of guessing.
Conversation history:
{hist_text}

Latest user message: {state['question']}

PDF Excerpts:
{context}
"""
    raw = ask_llm(prompt)
    mode = "ANSWER"
    body = raw
    if raw.upper().startswith("MODE:"):
        first_line, _, rest = raw.partition("\n")
        if "ASK" in first_line.upper():
            mode = "ASK"
        body = rest.strip() or raw

    return {"mode": mode, "final_answer": body}


def build_app():
    workflow = StateGraph(AgentState)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("retrieve_docs", retrieve_docs)
    workflow.add_node("generate_and_verify", generate_and_verify)

    workflow.add_edge(START, "rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve_docs")
    workflow.add_edge("retrieve_docs", "generate_and_verify")
    workflow.add_edge("generate_and_verify", END)
    return workflow.compile()


rag_agent = build_app()


def run_query(question: str, history: list[dict]) -> dict:
    start = time.perf_counter()
    result = rag_agent.invoke(
        {
            "question": question,
            "history": history,
            "rewritten_query": "",
            "docs": [],
            "mode": "ANSWER",
            "final_answer": "",
            "latency_s": 0.0,
        }
    )
    result["latency_s"] = round(time.perf_counter() - start, 2)
    return result
