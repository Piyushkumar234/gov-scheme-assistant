import streamlit as st
from graph import MODEL_NAME, run_query, transcribe_audio
from ingest import (
    PDF_DIR,
    delete_all_pdfs,
    delete_pdf,
    get_collection,
    get_embedder,
    index_pdf,
)

st.set_page_config(
    page_title="Gov Scheme Agentic RAG",
    page_icon="📄",
    layout="wide",
)

PDF_DIR.mkdir(parents=True, exist_ok=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None

with st.sidebar:
    st.subheader("Knowledge Base")
    uploaded_files = st.file_uploader(
        "PDF upload karein",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Index PDFs", use_container_width=True) and uploaded_files:
        with st.spinner("Embeddings ban rahe hain..."):
            embedder = get_embedder()
            collection = get_collection()
            total = 0
            for f in uploaded_files:
                save_path = PDF_DIR / f.name
                save_path.write_bytes(f.getvalue())
                total += index_pdf(
                    save_path, embedder=embedder, collection=collection
                )
        st.success(f"{total} chunks index ho gaye!")
        st.rerun()

    pdf_files = sorted(p.name for p in PDF_DIR.glob("*.pdf"))
    st.metric("Indexed Chunks", get_collection().count())
    st.caption(f"Model: `{MODEL_NAME}` | Embeddings: `BAAI/bge-m3`")

    if pdf_files:
        st.markdown("**Loaded PDFs (jo chahein rakhein ya hatayein):**")
        for name in pdf_files:
            col_name, col_del = st.columns([4, 1])
            col_name.caption(f"📄 {name}")
            if col_del.button("Delete", key=f"del_{name}"):
                removed = delete_pdf(name)
                st.toast(f"{name} hata di gayi ({removed} chunks removed)")
                st.rerun()

        if st.button("Clear All PDFs", use_container_width=True):
            removed = delete_all_pdfs()
            st.toast(f"Saari PDFs aur {removed} chunks hata diye gaye")
            st.rerun()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_audio_id = None
        st.rerun()

st.title("Gov Scheme Assistant")
st.caption(
    "Hybrid RAG (BGE-M3 + Chroma) • Multi-turn LangGraph Agent • Voice + Citations"
)

if not st.session_state.messages:
    st.markdown("**Quick demo questions:**")
    sample_questions = [
        "PM Kisan me ek saal me kitna paisa aur kitni kist milti hai?",
        "70 saal se upar ke senior citizens ke liye Ayushman Bharat me kya rule hai?",
        "Kya mujhe is yojana ka labh milega?",
    ]
    cols = st.columns(len(sample_questions))
    for col, q in zip(cols, sample_questions):
        if col.button(q, use_container_width=True):
            st.session_state.pending_prompt = q
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])
        if msg.get("sources"):
            with st.expander("Retrieved Source Chunks"):
                for s in msg["sources"]:
                    st.markdown(
                        f"**{s['source']} — Page {s['page']}** (hybrid score: `{s['score']}`)"
                    )
                    st.write(s["text"])

chat_val = st.chat_input(
    "Apna sawal likhein ya mic se bolein...",
    accept_audio=True,
    audio_sample_rate=16000,
)

prompt = st.session_state.pending_prompt
st.session_state.pending_prompt = None

if chat_val:
    if chat_val.text and chat_val.text.strip():
        prompt = chat_val.text.strip()
    elif chat_val.audio is not None:
        audio_id = f"{chat_val.audio.name}_{chat_val.audio.size}"
        if audio_id != st.session_state.last_audio_id:
            st.session_state.last_audio_id = audio_id
            with st.spinner("Awaaz ko text me badla ja raha hai..."):
                prompt = transcribe_audio(
                    chat_val.audio.getvalue(),
                    mime_type=chat_val.audio.type or "audio/wav",
                )

if prompt:
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Hybrid retrieval aur citation check chal raha hai..."):
            result = run_query(prompt, prior_history)

        answer = result["final_answer"]
        sources = result.get("docs", [])
        meta_line = (
            f"Mode: `{result['mode']}` • Latency: `{result['latency_s']}s` • "
            f"Search query: `{result['rewritten_query']}`"
        )
        st.markdown(answer)
        st.caption(meta_line)
        if sources:
            with st.expander("Retrieved Source Chunks"):
                for s in sources:
                    st.markdown(
                        f"**{s['source']} — Page {s['page']}** (hybrid score: `{s['score']}`)"
                    )
                    st.write(s["text"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "meta": meta_line,
            "sources": sources,
        }
    )
