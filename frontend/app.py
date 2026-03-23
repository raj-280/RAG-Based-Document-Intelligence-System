"""
app.py — Streamlit frontend for the RAG Assistant.

Architecture principle:
    This module has ZERO imports from the backend package.
    All communication with the FastAPI backend happens exclusively via HTTP
    requests to BACKEND_URL (set in .env). The frontend is independently
    deployable — it can run on a different host, Docker container, or
    Streamlit Cloud without any Python path coupling to the backend.

HTTP API contract (all calls go to BACKEND_URL):
    GET    /api/v1/health                 → HealthResponse JSON
    POST   /api/v1/ingest (multipart)     → IngestResponse JSON
    POST   /api/v1/query  (JSON body)     → QueryResponse JSON
    GET    /api/v1/documents              → DocumentsResponse JSON
    DELETE /api/v1/document/{filename}    → DeleteResponse JSON

Session state keys:
    messages      (list[dict]):  Full chat history — both user and assistant turns.
                                  Assistant turns include sources, chunks, timing.
    ingested_docs (list[str]):   Cached filenames from GET /api/v1/documents.
                                  Refreshed on upload, delete, and Refresh button.

Run:
    cd frontend
    cp .env.example .env          # set BACKEND_URL if needed
    streamlit run app.py --server.port 8501
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

# ── Load environment ───────────────────────────────────────────────────────────
# Search for .env next to this file first; fall back to current directory.
_ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=str(_ENV_PATH) if _ENV_PATH.exists() else ".env")

BACKEND_URL: str = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

# Image display settings
IMAGE_SCORE_THRESHOLD: float = 0.5   # only show image if rerank_score >= this
MAX_IMAGES_PER_ANSWER: int   = 1     # never show more than 1 image per answer

# Request timeouts (seconds)
_TIMEOUT_HEALTH:  int = 4     # short — just a ping
_TIMEOUT_INGEST:  int = 1200  # 20 minutes — Groq vision calls per image take time
_TIMEOUT_QUERY:   int = 300   # 5 minutes — first query slow on CPU (model warm-up)
_TIMEOUT_DELETE:  int = 10


# ══════════════════════════════════════════════════════════════════════════════
#  API HELPER FUNCTIONS  —  one per backend endpoint, zero Streamlit calls
# ══════════════════════════════════════════════════════════════════════════════

def check_health() -> dict:
    """
    Call GET /api/v1/health and return the parsed response body.

    Used by the sidebar to display live status of ML models and Pinecone.
    A short timeout is used so the sidebar renders quickly even if the
    backend is still starting up.

    Returns:
        dict: Health response body, e.g.
              {"status": "healthy", "models_loaded": True,
               "pinecone_connected": True, "groq_configured": True,
               "gemini_configured": False}
              Empty dict {} if the backend is unreachable or returns an error.
    """
    try:
        r = requests.get(
            f"{BACKEND_URL}/api/v1/health",
            timeout=_TIMEOUT_HEALTH,
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


def call_ingest(file_bytes: bytes, filename: str) -> dict:
    """
    Call POST /api/v1/ingest to index one uploaded file.

    Sends the file as multipart/form-data to match the FastAPI UploadFile
    parameter in the ingest router.

    Args:
        file_bytes (bytes): Raw bytes from Streamlit's UploadedFile.getvalue().
        filename   (str):   Original filename — stored as the 'source' metadata
                             field in every chunk record on the backend.

    Returns:
        dict: IngestResponse body, e.g.
              {"status": "success", "filename": "report.pdf",
               "chunks_created": 87, "message": "Successfully ingested…"}
              On any error:
              {"status": "error", "filename": filename,
               "chunks_created": 0, "message": "<error description>"}
    """
    try:
        r = requests.post(
            f"{BACKEND_URL}/api/v1/ingest",
            files={"file": (filename, file_bytes)},
            timeout=_TIMEOUT_INGEST,
        )
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as exc:
        detail = ""
        try:
            detail = exc.response.json().get("detail", "")
        except Exception:
            pass
        return {
            "status": "error",
            "filename": filename,
            "chunks_created": 0,
            "message": f"HTTP {exc.response.status_code}: {detail or str(exc)}",
        }
    except requests.ConnectionError:
        return {
            "status": "error",
            "filename": filename,
            "chunks_created": 0,
            "message": f"Cannot connect to backend at {BACKEND_URL}. Is the server running?",
        }
    except Exception as exc:
        return {"status": "error", "filename": filename, "chunks_created": 0, "message": str(exc)}


def call_query(
    question: str,
    chat_history: list[dict],
    filter_sources: list[str] | None,
) -> dict:
    """
    Call POST /api/v1/query to run the full RAG pipeline for a user question.

    The backend runs: query expansion → multi-embedding → hybrid dense+BM25
    retrieval → RRF fusion → cross-encoder reranking → small-to-big L1
    context expansion → Groq/Gemini LLM generation.

    Args:
        question        (str):             The user's current question.
        chat_history    (list[dict]):      Prior conversation turns for multi-turn
                                            context. Format: [{"role": "user"/"assistant",
                                                               "content": "..."}]
        filter_sources  (list[str]|None):  If non-empty, restrict retrieval to
                                            these filenames. None or [] = search all.

    Returns:
        dict: QueryResponse body, e.g.
              {"answer": "...", "sources": ["file.pdf (page 3)"],
               "chunks_used": [...], "retrieval_method": "hybrid+rrf+rerank (…)"}
              On error:
              {"answer": "<error message>", "sources": [],
               "chunks_used": [], "retrieval_method": "error"}
    """
    payload: dict = {
        "question": question,
        "top_k": 5,
        "filter_sources": filter_sources if filter_sources else None,
        "chat_history": chat_history,
    }
    try:
        r = requests.post(
            f"{BACKEND_URL}/api/v1/query",
            json=payload,
            timeout=_TIMEOUT_QUERY,
        )
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as exc:
        detail = ""
        try:
            detail = exc.response.json().get("detail", "")
        except Exception:
            pass
        return {
            "answer": f"Query failed — {detail or str(exc)}",
            "sources": [],
            "chunks_used": [],
            "retrieval_method": "error",
            "answer_source": "error",
        }
    except requests.ConnectionError:
        return {
            "answer": f"Cannot reach backend at {BACKEND_URL}. Is the server running?",
            "sources": [],
            "chunks_used": [],
            "retrieval_method": "error",
            "answer_source": "error",
        }
    except Exception as exc:
        return {"answer": f"Unexpected error: {exc}", "sources": [], "chunks_used": [], "retrieval_method": "error", "answer_source": "error"}


def get_documents() -> list[str]:
    """
    Call GET /api/v1/documents and return the list of indexed filenames.

    Used to populate the sidebar document list, delete controls, and
    source filter multiselect.

    Returns:
        list[str]: Sorted filenames currently in the vector store,
                   e.g. ["annual_report.pdf", "q3_data.xlsx"].
                   Returns [] on any error (backend unreachable, empty index).
    """
    try:
        r = requests.get(
            f"{BACKEND_URL}/api/v1/documents",
            timeout=_TIMEOUT_HEALTH,
        )
        r.raise_for_status()
        return r.json().get("documents", [])
    except Exception:
        return []


def delete_document(filename: str) -> bool:
    """
    Call DELETE /api/v1/document/{filename} to remove a document from all indexes.

    The backend deletes all Pinecone vectors and BM25 index entries whose
    metadata.source matches the given filename.

    Args:
        filename (str): Exact filename string as returned by get_documents().

    Returns:
        bool: True if the backend confirmed status == "success", False otherwise.
    """
    try:
        r = requests.delete(
            f"{BACKEND_URL}/api/v1/document/{filename}",
            timeout=_TIMEOUT_DELETE,
        )
        r.raise_for_status()
        return r.json().get("status") == "success"
    except Exception:
        return False


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════

def init_session_state() -> None:
    """
    Initialise Streamlit session_state keys that must persist across reruns.

    Streamlit re-executes the entire script on every user interaction.
    Any value that should survive reruns (chat history, cached doc list)
    must live in st.session_state.

    Keys initialised:
        messages       (list[dict]):  Full chat history for display and API calls.
                                       User turns: {role, content}.
                                       Assistant turns: {role, content, sources,
                                       chunks, retrieval_method, elapsed}.
        ingested_docs  (list[str]):   Cached list of indexed filenames from
                                       the backend. Refreshed on upload/delete.

    Returns:
        None
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "ingested_docs" not in st.session_state:
        st.session_state.ingested_docs = []


# ══════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════

def inject_css() -> None:
    """
    Inject custom CSS to refine Streamlit's default appearance.

    Why inject CSS?
        Streamlit does not expose a component-level styling API. Injecting
        via st.markdown(unsafe_allow_html=True) is the officially documented
        approach used by Streamlit's own component library.

    Styles applied:
        - IBM Plex Sans + IBM Plex Mono as the type system (technical, readable).
        - Dark sidebar (#0f1117) with monospace labels.
        - Subtle fade-slide animation for new chat messages.
        - Source pill badges (indigo background, small caps).
        - Chunk cards with an accent left-border.
        - Status indicator dots (green/red/yellow circles).
        - Retrieval method badge (green tinted).
        - Cleaned-up Streamlit chrome (hide menu/footer).

    Returns:
        None
    """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

        /* ── Global font ─────────────────────────────────────── */
        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', sans-serif !important;
        }

        /* ── Hide Streamlit chrome ───────────────────────────── */
        #MainMenu, footer, header { visibility: hidden; }

        /* ── Main content width ──────────────────────────────── */
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 7rem;
            max-width: 840px;
        }

        /* ── Sidebar ─────────────────────────────────────────── */
        section[data-testid="stSidebar"] {
            background: #0d1117;
            border-right: 1px solid #1c2132;
        }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label {
            color: #c9d1d9 !important;
        }
        section[data-testid="stSidebar"] .stButton > button {
            background: #161b22;
            border: 1px solid #30363d;
            color: #c9d1d9;
            border-radius: 6px;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.74rem;
            letter-spacing: 0.04em;
            transition: all 0.15s;
            padding: 0.35rem 0.75rem;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            background: #21262d;
            border-color: #58a6ff;
            color: #e6edf3;
        }
        /* Delete button variant — compact */
        section[data-testid="stSidebar"] button[kind="secondary"] {
            padding: 0.1rem 0.4rem !important;
            font-size: 0.65rem !important;
        }

        /* ── Chat message animation ──────────────────────────── */
        [data-testid="stChatMessage"] {
            animation: msgIn 0.22s ease-out both;
            border-radius: 10px;
        }
        @keyframes msgIn {
            from { opacity: 0; transform: translateY(8px); }
            to   { opacity: 1; transform: translateY(0); }
        }

        /* ── Source pill badges ──────────────────────────────── */
        .src-pill {
            display: inline-block;
            background: #dbeafe;
            color: #1d4ed8;
            border-radius: 999px;
            padding: 2px 11px;
            font-size: 0.71rem;
            font-family: 'IBM Plex Mono', monospace;
            margin: 2px 3px;
            font-weight: 500;
        }

        /* ── Chunk cards ─────────────────────────────────────── */
        .chunk-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 3px solid #6366f1;
            border-radius: 7px;
            padding: 0.6rem 0.9rem;
            margin: 0.4rem 0;
            font-size: 0.81rem;
            line-height: 1.6;
            color: #334155;
        }
        .chunk-meta {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.67rem;
            color: #94a3b8;
            margin-bottom: 0.3rem;
        }

        /* ── Retrieval badge ─────────────────────────────────── */
        .ret-badge {
            display: inline-block;
            background: #f0fdf4;
            color: #15803d;
            border: 1px solid #bbf7d0;
            border-radius: 4px;
            padding: 2px 8px;
            font-size: 0.67rem;
            font-family: 'IBM Plex Mono', monospace;
            margin-top: 8px;
        }

        /* ── Timing annotation ───────────────────────────────── */
        .timing {
            font-size: 0.67rem;
            color: #94a3b8;
            font-family: 'IBM Plex Mono', monospace;
            margin-top: 4px;
        }

        /* ── Status dots ─────────────────────────────────────── */
        .dot-row {
            display: flex;
            align-items: center;
            gap: 8px;
            margin: 4px 0;
            font-size: 0.77rem;
            color: #8b949e;
        }
        .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
        .dot.green  { background: #3fb950; }
        .dot.red    { background: #f85149; }
        .dot.yellow { background: #d29922; }

        /* ── Section labels ──────────────────────────────────── */
        .sec-label {
            font-size: 0.67rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #484f58;
            margin-bottom: 6px;
            margin-top: 2px;
            font-family: 'IBM Plex Mono', monospace;
        }

        /* ── Doc row ─────────────────────────────────────────── */
        .doc-name {
            font-size: 0.72rem;
            font-family: 'IBM Plex Mono', monospace;
            color: #8b949e;
            overflow: hidden;
            white-space: nowrap;
            text-overflow: ellipsis;
            margin: 2px 0;
        }

        /* ── Empty state ─────────────────────────────────────── */
        .empty-wrap {
            text-align: center;
            padding: 4rem 1rem 3rem;
            color: #64748b;
        }
        .empty-wrap h2 {
            font-weight: 300;
            font-size: 1.4rem;
            margin-bottom: 0.5rem;
            color: #475569;
        }
        .empty-wrap p { font-size: 0.85rem; margin: 0.25rem 0; }

        /* ── Progress bar accent ─────────────────────────────── */
        .stProgress > div > div { background: #6366f1 !important; }

        /* ── File uploader ───────────────────────────────────── */
        [data-testid="stFileUploader"] section {
            border: 1.5px dashed #30363d !important;
            border-radius: 8px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar() -> list[str]:
    """
    Render the complete sidebar and return the active source filter list.

    Sidebar sections in order:
        1. Title + backend URL.
        2. Backend health status (coloured dots per component).
        3. File uploader + "Ingest Documents" button with per-file progress.
        4. Indexed documents list with per-file Delete buttons.
        5. Source filter multiselect.
        6. Clear Chat button.

    State mutations:
        st.session_state.ingested_docs is updated whenever:
            - Ingestion completes successfully.
            - A document is deleted.
            - The Refresh button is clicked.

    Returns:
        list[str]: Selected source filter filenames (may be empty = search all).
    """
    with st.sidebar:
        # ── Title ────────────────────────────────────────────────────
        st.markdown(
            "<p style='font-family:IBM Plex Mono,monospace;"
            "font-size:1.05rem;font-weight:500;letter-spacing:0.05em;"
            "color:#e6edf3;margin:0 0 2px 0;'>⬡ RAG ASSISTANT</p>"
            f"<p style='font-size:0.62rem;color:#484f58;"
            f"font-family:IBM Plex Mono,monospace;margin:0 0 12px 0;'>{BACKEND_URL}</p>",
            unsafe_allow_html=True,
        )
        st.divider()

        # ── 1. Health ─────────────────────────────────────────────────
        _sidebar_health()
        st.divider()

        # ── 2. Upload ─────────────────────────────────────────────────
        _sidebar_upload()
        st.divider()

        # ── 3. Documents ──────────────────────────────────────────────
        _sidebar_documents()
        st.divider()

        # ── 4. Filter ─────────────────────────────────────────────────
        filter_sources = _sidebar_filter()
        st.divider()

        # ── 5. Clear chat ─────────────────────────────────────────────
        _sidebar_chat_controls()

    return filter_sources


def _sidebar_health() -> None:
    """
    Poll the backend health endpoint and render colour-coded status rows.

    Each row shows a green / red / yellow dot alongside a component label:
        - Overall status (healthy / degraded)
        - ML models loaded
        - Pinecone connected
        - Groq API key set
        - Gemini API key set

    If the backend is unreachable a single red row is shown with a hint
    to check that the FastAPI server is running.

    Returns:
        None
    """
    st.markdown("<p class='sec-label'>System Status</p>", unsafe_allow_html=True)

    health = check_health()

    if not health:
        st.markdown(
            "<div class='dot-row'><div class='dot red'></div>"
            "<span style='color:#f85149;'>Backend unreachable</span></div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Start backend: `uvicorn api.main:app --port 8000`")
        return

    def _row(ok: bool | None, label: str, yellow: bool = False) -> str:
        """
        Build an HTML dot-row string for a single status item.

        Args:
            ok     (bool|None): True = green, False = red, None uses yellow if yellow=True.
            label  (str):       Display label for this row.
            yellow (bool):      If True and ok is False, use yellow dot instead of red.

        Returns:
            str: HTML string for one status row.
        """
        if ok:
            cls = "green"
        elif yellow and not ok:
            cls = "yellow"
        else:
            cls = "red"
        return (
            f"<div class='dot-row'>"
            f"<div class='dot {cls}'></div>"
            f"<span>{label}</span>"
            f"</div>"
        )

    html = (
        _row(health.get("status") == "healthy",          health.get("status", "unknown").upper())
        + _row(health.get("models_loaded", False),        "Models loaded")
        + _row(health.get("pinecone_connected", False),   "Pinecone")
        + _row(health.get("groq_configured", False),      "Groq API key")
        + _row(health.get("gemini_configured", False),    "Gemini API key", yellow=True)
    )
    st.markdown(html, unsafe_allow_html=True)


def _sidebar_upload() -> None:
    """
    Render the file uploader and Ingest button.

    Accepts multiple PDF / Excel files simultaneously. When "Ingest Documents"
    is clicked, each file is sent to call_ingest() one by one with a shared
    progress bar. Results (chunk count or error message) are displayed inline.

    After all files are processed, st.session_state.ingested_docs is refreshed
    from the backend and st.rerun() is called.

    Returns:
        None
    """
    st.markdown("<p class='sec-label'>Upload Documents</p>", unsafe_allow_html=True)

    uploaded = st.file_uploader(
        label="Select files",
        type=["pdf", "xlsx", "xls", "xlsm"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Supports PDF (text + tables + OCR) and Excel (all sheets).",
        key="uploader",
    )

    if uploaded:
        st.caption(f"{len(uploaded)} file(s) ready")

    if st.button(
        "⬆  Ingest Documents",
        disabled=not uploaded,
        use_container_width=True,
        key="btn_ingest",
    ):
        _run_ingestion(uploaded)


def _run_ingestion(files: list) -> None:
    """
    Ingest each file sequentially, updating a shared progress bar.

    For each file:
        1. Advance the progress bar to reflect the current file's position.
        2. Call call_ingest(file_bytes, filename).
        3. Accumulate a success (green) or error (red) line for display.

    After all files, the progress bar is cleared, result lines are shown,
    st.session_state.ingested_docs is refreshed, and st.rerun() is called.

    Args:
        files (list): List of Streamlit UploadedFile objects.

    Returns:
        None
    """
    prog = st.empty()
    lines: list[str] = []

    for i, uf in enumerate(files):
        prog.progress(i / len(files), text=f"Ingesting {uf.name}…")
        result = call_ingest(uf.getvalue(), uf.name)

        if result.get("status") == "success":
            n = result.get("chunks_created", 0)
            lines.append(
                f"<div style='color:#3fb950;font-size:0.71rem;"
                f"font-family:IBM Plex Mono,monospace;margin:2px 0;'>"
                f"✓ {uf.name} — {n} chunks</div>"
            )
        else:
            msg = result.get("message", "Unknown error")
            lines.append(
                f"<div style='color:#f85149;font-size:0.71rem;"
                f"font-family:IBM Plex Mono,monospace;margin:2px 0;'>"
                f"✗ {uf.name}: {msg[:60]}</div>"
            )

    prog.progress(1.0, text="Done.")
    time.sleep(0.35)
    prog.empty()

    if lines:
        st.markdown("".join(lines), unsafe_allow_html=True)

    st.session_state.ingested_docs = get_documents()
    st.rerun()


def _sidebar_documents() -> None:
    """
    Render the indexed document list with per-file delete controls.

    Each document row shows:
        - Truncated filename (ellipsis if > 26 chars).
        - A small "✕" button that calls delete_document() when clicked.

    A Refresh button at the top re-fetches the list from the backend
    (useful when documents were indexed from another client or session).

    On delete: document list is refreshed and st.rerun() is called.

    Returns:
        None
    """
    hdr, btn = st.columns([4, 1])
    with hdr:
        st.markdown("<p class='sec-label'>Indexed Documents</p>", unsafe_allow_html=True)
    with btn:
        if st.button("↻", key="btn_refresh", help="Refresh list from backend"):
            st.session_state.ingested_docs = get_documents()
            st.rerun()

    docs = st.session_state.ingested_docs

    if not docs:
        st.markdown(
            "<p style='font-size:0.72rem;color:#484f58;font-style:italic;'>"
            "No documents indexed yet.</p>",
            unsafe_allow_html=True,
        )
        return

    for doc in docs:
        left, right = st.columns([5, 1])
        with left:
            display = doc if len(doc) <= 26 else doc[:23] + "…"
            st.markdown(
                f"<p class='doc-name'>📄 {display}</p>",
                unsafe_allow_html=True,
            )
        with right:
            if st.button("✕", key=f"del_{doc}", help=f"Delete {doc}"):
                with st.spinner(f"Deleting {doc}…"):
                    ok = delete_document(doc)
                if ok:
                    st.session_state.ingested_docs = get_documents()
                    st.rerun()
                else:
                    st.error(f"Failed to delete {doc}")


def _sidebar_filter() -> list[str]:
    """
    Render the source filter multiselect in the sidebar.

    When one or more filenames are selected, queries are restricted to those
    documents only. The selection is passed to call_query() as filter_sources.
    Selecting nothing means "search all indexed documents."

    Returns:
        list[str]: Currently selected filenames. Empty list = no filter.
    """
    st.markdown("<p class='sec-label'>Filter Sources</p>", unsafe_allow_html=True)

    docs = st.session_state.ingested_docs
    if not docs:
        st.markdown(
            "<p style='font-size:0.71rem;color:#484f58;font-style:italic;'>"
            "Upload documents to enable filtering.</p>",
            unsafe_allow_html=True,
        )
        return []

    selected: list[str] = st.multiselect(
        label="Search only in:",
        options=docs,
        default=[],
        label_visibility="collapsed",
        placeholder="All documents",
        key="filter_ms",
    )

    if selected:
        st.caption(f"🎯 {len(selected)} / {len(docs)} selected")

    return selected


def _sidebar_chat_controls() -> None:
    """
    Render the Clear Chat button at the bottom of the sidebar.

    Clears st.session_state.messages and calls st.rerun() so the main
    area empties immediately.

    Returns:
        None
    """
    st.markdown("<p class='sec-label'>Chat</p>", unsafe_allow_html=True)
    if st.button("🗑  Clear Chat", use_container_width=True, key="btn_clear"):
        st.session_state.messages = []
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════

def render_main(filter_sources: list[str]) -> None:
    """
    Render the main chat area: header, history, input, and answer display.

    Sections:
        1. Page header (title + subtitle).
        2. Active filter info banner (if filters are applied).
        3. Empty state (if no messages and no docs indexed).
        4. Full message history from st.session_state.messages.
           - User messages: plain bubble.
           - Assistant messages: answer + "View Sources" expander.
        5. st.chat_input() at the bottom.
           - On submit: show user bubble → spinner → answer → sources expander
             → append both turns to session state → st.rerun().

    Args:
        filter_sources (list[str]): Active source filter from the sidebar.

    Returns:
        None
    """
    # ── Header ────────────────────────────────────────────────────────
    st.markdown(
        "<h1 style='font-family:IBM Plex Mono,monospace;font-size:1.55rem;"
        "font-weight:500;letter-spacing:0.02em;margin-bottom:2px;'>"
        "RAG Assistant</h1>"
        "<p style='color:#64748b;font-size:0.84rem;margin-top:0;'>"
        "Ask questions about your indexed documents — "
        "powered by hybrid retrieval and cross-encoder reranking.</p>",
        unsafe_allow_html=True,
    )

    # ── Filter banner ─────────────────────────────────────────────────
    if filter_sources:
        labels = ", ".join(f"`{f}`" for f in filter_sources)
        st.info(f"🎯 Filtering search to: {labels}")

    # ── Empty state ───────────────────────────────────────────────────
    no_docs = len(st.session_state.ingested_docs) == 0
    no_msgs = len(st.session_state.messages) == 0

    # ── Empty state info (but still show chat input) ─────────────────
    if no_docs and no_msgs:
        st.markdown(
            "<div class='empty-wrap'>"
            "<h2>No documents indexed yet</h2>"
            "<p>Upload PDF or Excel files using the sidebar to get started.</p>"
            "<p style='margin-top:1rem;font-size:0.75rem;color:#94a3b8;'>"
            "You can still ask general knowledge questions below.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

    # ── Message history ───────────────────────────────────────────────
    for msg in st.session_state.messages:
        _render_message(msg)

    # ── Chat input ────────────────────────────────────────────────────
    question = st.chat_input(
        placeholder="Ask a question about your documents…",
        key="chat_input",
    )
    if question:
        _handle_question(question, filter_sources)


def _render_message(msg: dict) -> None:
    """
    Render a single message from st.session_state.messages.

    User messages: plain st.chat_message("user") bubble with the content.
    Assistant messages: bubble with answer text + "View Sources" expander
    showing source pills, chunk cards, retrieval method badge, and timing.

    Args:
        msg (dict): Message dict. Required key: role (str), content (str).
                    Optional (assistant only): sources (list[str]),
                    chunks (list[dict]), retrieval_method (str), elapsed (float).

    Returns:
        None
    """
    role = msg.get("role", "user")
    with st.chat_message(role):
        if role == "assistant":
            answer_source = msg.get("answer_source", "document")
            if answer_source == "document":
                st.markdown(
                    "<span style='font-size:0.72rem;color:#22c55e;"
                    "font-family:IBM Plex Mono,monospace;'>📄 From your documents</span>",
                    unsafe_allow_html=True,
                )
            elif answer_source == "general":
                st.markdown(
                    "<span style='font-size:0.72rem;color:#f59e0b;"
                    "font-family:IBM Plex Mono,monospace;'>"
                    "🌐 General knowledge — not found in your documents</span>",
                    unsafe_allow_html=True,
                )
        st.markdown(msg.get("content", ""))
        if role == "assistant":
            _render_sources_expander(
                sources=msg.get("sources", []),
                chunks=msg.get("chunks", []),
                retrieval_method=msg.get("retrieval_method", ""),
                elapsed=msg.get("elapsed"),
            )


def _render_sources_expander(
    sources: list[str],
    chunks: list[dict],
    retrieval_method: str,
    elapsed: float | None,
) -> None:
    """
    Render the collapsible "View Sources" panel beneath an assistant message.

    Panel contents:
        - Source pill badges: one per unique citation string from the API.
        - Chunk cards: retrieved text passages with source, page, size, and
          cross-encoder rerank score for each passage used by the LLM.
        - Retrieval method badge: compact description of the pipeline path
          (e.g. "hybrid+rrf+rerank (queries=3, dense=8, sparse=5, …)").
        - Response time: seconds taken for the full backend round-trip.

    The expander is omitted entirely if there are no sources and no chunks.

    Args:
        sources          (list[str]):  Citation strings e.g. ["report.pdf (page 3)"].
        chunks           (list[dict]): Backend's chunks_used field. Each dict has:
                                        text, source, page_number, size/level,
                                        rerank_score / rrf_score.
        retrieval_method (str):        Pipeline description from the backend.
        elapsed          (float|None): Wall-clock seconds for the query.

    Returns:
        None
    """
    if not sources and not chunks:
        return

    n_src = len(sources)
    n_chunks = len(chunks)
    label = f"View Sources ({n_src})" if n_src else f"View {n_chunks} Chunks"

    with st.expander(label, expanded=False):

        # Source pills
        if sources:
            pills = " ".join(f"<span class='src-pill'>{s}</span>" for s in sources)
            st.markdown(pills, unsafe_allow_html=True)
            st.markdown("")

        # Chunk cards
        if chunks:
            st.markdown(
                f"<p style='font-size:0.71rem;color:#94a3b8;"
                f"font-family:IBM Plex Mono,monospace;margin:0 0 6px 0;'>"
                f"{n_chunks} context passage(s) sent to LLM:</p>",
                unsafe_allow_html=True,
            )
            for i, chunk in enumerate(chunks, 1):
                src    = chunk.get("source", "?")
                page   = chunk.get("page_number", "?")
                size   = chunk.get("size", chunk.get("level", ""))
                text   = chunk.get("text", "")
                score  = chunk.get("rerank_score", chunk.get("rrf_score"))

                size_str  = f"L{size}" if isinstance(size, int) else str(size)
                score_str = f"  ·  score {score:.4f}" if score is not None else ""
                snippet   = text[:380] + ("…" if len(text) > 380 else "")

                st.markdown(
                    f"<div class='chunk-card'>"
                    f"<div class='chunk-meta'>#{i} · {src} · page {page} · {size_str}{score_str}</div>"
                    f"{snippet}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        # Footer: retrieval badge + timing
        footer = ""
        if retrieval_method:
            footer += f"<span class='ret-badge'>{retrieval_method}</span>"
        if elapsed is not None:
            footer += f"<div class='timing'>⏱ {elapsed:.2f} s</div>"
        if footer:
            st.markdown(footer, unsafe_allow_html=True)

        # ── Related image display ──────────────────────────────────────
        # Filter to image_summary chunks that scored above threshold
        image_candidates = [
            c for c in chunks
            if c.get("content_type") == "image_summary"
            and c.get("image_id", "").strip()
            and c.get("rerank_score", 0) >= IMAGE_SCORE_THRESHOLD
        ]

        # Sort by rerank_score descending, keep only the top 1
        top_images = sorted(
            image_candidates,
            key=lambda x: x.get("rerank_score", 0),
            reverse=True,
        )[:MAX_IMAGES_PER_ANSWER]

        for img_chunk in top_images:
            image_id = img_chunk.get("image_id", "")
            score    = img_chunk.get("rerank_score", 0)
            source   = img_chunk.get("source", "")
            page     = img_chunk.get("page_number", "?")

            st.markdown(
                f"<p style='font-size:0.72rem;color:#94a3b8;"
                f"font-family:IBM Plex Mono,monospace;margin:12px 0 4px 0;'>"
                f"📷 Related image — {source} · page {page} · "
                f"score {score:.3f}</p>",
                unsafe_allow_html=True,
            )

            try:
                img_response = requests.get(
                    f"{BACKEND_URL}/api/v1/image/{image_id}",
                    timeout=10,
                )

                if img_response.status_code == 200:
                    st.image(img_response.content, use_container_width=True)

                elif img_response.status_code == 404:
                    st.warning(
                        f"⚠️ Image '{image_id}' not found on the server. "
                        f"The file may have been deleted from `data/images/`. "
                        f"Re-ingest **{source}** to restore it."
                    )

                else:
                    st.error(
                        f"❌ Failed to load image '{image_id}'. "
                        f"Server returned HTTP {img_response.status_code}. "
                        f"Check the backend logs for details."
                    )

            except requests.ConnectionError:
                st.error(
                    f"❌ Cannot connect to backend at {BACKEND_URL} "
                    f"to load image '{image_id}'. Is the server running?"
                )

            except requests.Timeout:
                st.error(
                    f"❌ Request timed out loading image '{image_id}'. "
                    f"The backend may be busy. Please try again."
                )

            except Exception as exc:
                st.error(
                    f"❌ Unexpected error loading image '{image_id}': {exc}"
                )


def _handle_question(question: str, filter_sources: list[str]) -> None:
    """
    Process a new user question: display it immediately, query backend, display answer.

    Steps:
        1. Append user message to session state.
        2. Render user bubble immediately (before the API call) for responsiveness.
        3. Build last-6-message history for the backend multi-turn context.
        4. Display assistant bubble with a spinner while the query runs.
        5. Call call_query() inside the assistant bubble.
        6. Render answer + sources expander inside the bubble.
        7. Append assistant message (with sources, chunks, timing) to session state.
        8. Call st.rerun() so the permanent _render_message() loop takes over.

    Why st.rerun() at the end?
        After appending to session state, st.rerun() ensures the full history
        is rendered by the standard loop (preventing a doubled render) and
        the chat input is cleared cleanly.

    Args:
        question       (str):       The user's typed question.
        filter_sources (list[str]): Active source filter from sidebar.

    Returns:
        None
    """
    question = question.strip()
    if not question:
        return

    # 1. Append user turn immediately
    st.session_state.messages.append({"role": "user", "content": question})

    # 2. Render user bubble right away
    with st.chat_message("user"):
        st.markdown(question)

    # 3. Build history — last 6 messages, excluding the one just added
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ][-6:]

    # 4-6. Query backend inside assistant bubble
    t0 = time.perf_counter()
    with st.chat_message("assistant"):
        with st.spinner("Searching documents…"):
            result = call_query(
                question=question,
                chat_history=history,
                filter_sources=filter_sources if filter_sources else None,
            )
        elapsed = time.perf_counter() - t0

        answer           = result.get("answer", "No answer returned.")
        sources          = result.get("sources", [])
        chunks           = result.get("chunks_used", [])
        retrieval_method = result.get("retrieval_method", "")
        answer_source    = result.get("answer_source", "document")

        # Show answer source label
        if answer_source == "document":
            st.markdown(
                "<span style='font-size:0.72rem;color:#22c55e;"
                "font-family:IBM Plex Mono,monospace;'>📄 From your documents</span>",
                unsafe_allow_html=True,
            )
        elif answer_source == "general":
            st.markdown(
                "<span style='font-size:0.72rem;color:#f59e0b;"
                "font-family:IBM Plex Mono,monospace;'>"
                "🌐 General knowledge — not found in your documents</span>",
                unsafe_allow_html=True,
            )

        st.markdown(answer)
        _render_sources_expander(sources, chunks, retrieval_method, elapsed)

    # 7. Append assistant turn with full metadata
    st.session_state.messages.append({
        "role":             "assistant",
        "content":          answer,
        "sources":          sources,
        "chunks":           chunks,
        "retrieval_method": retrieval_method,
        "elapsed":          elapsed,
        "answer_source":    answer_source,
    })

    # 8. Rerun so the history loop takes over cleanly
    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    Configure Streamlit page and orchestrate all UI components.

    Call order (st.set_page_config MUST be first):
        1. st.set_page_config()  — page title, icon, layout.
        2. inject_css()          — custom styles before any content.
        3. init_session_state()  — ensure all state keys exist.
        4. Lazy doc list load    — fetch from backend on first run only.
        5. render_sidebar()      — draw sidebar, return active filter.
        6. render_main()         — draw main chat area.

    Returns:
        None
    """
    st.set_page_config(
        page_title="RAG Assistant",
        page_icon="⬡",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_css()
    init_session_state()

    # Fetch document list once per session (not on every rerun)
    if not st.session_state.ingested_docs:
        st.session_state.ingested_docs = get_documents()

    filter_sources = render_sidebar()
    render_main(filter_sources)


if __name__ == "__main__":
    main()