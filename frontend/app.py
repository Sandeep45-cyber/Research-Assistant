"""
Streamlit Frontend — Research Assistant UI.
"""
import os
import streamlit as st
import httpx
import time
import json

# ── Configuration ────────────────────────────────────────────────
API_BASE = os.getenv("API_BASE", "http://localhost:8000/api")

st.set_page_config(
    page_title="🔬 Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        font-size: 1.05rem;
        margin: 0.5rem 0 0 0;
    }

    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .status-ready { background: #d4edda; color: #155724; }
    .status-processing { background: #fff3cd; color: #856404; }
    .status-error { background: #f8d7da; color: #721c24; }
    .status-uploaded { background: #cce5ff; color: #004085; }

    .answer-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
    }

    .verification-pass {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        padding: 1rem 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #28a745;
        margin: 0.5rem 0;
    }
    .verification-fail {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeeba 100%);
        padding: 1rem 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #ffc107;
        margin: 0.5rem 0;
    }

    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border: 1px solid #eee;
    }
    .metric-card h3 {
        color: #667eea;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
    }
    .metric-card p {
        color: #666;
        font-size: 0.85rem;
        margin: 0.3rem 0 0 0;
    }

    .doc-item {
        background: white;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border: 1px solid #eee;
        transition: all 0.2s ease;
    }
    .doc-item:hover {
        border-color: #667eea;
        box-shadow: 0 2px 12px rgba(102, 126, 234, 0.15);
    }

    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        box-shadow: 0 4px 16px rgba(102, 126, 234, 0.4);
        transform: translateY(-1px);
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
</style>
""", unsafe_allow_html=True)


# ── Helper Functions ─────────────────────────────────────────────

def api_request(method: str, endpoint: str, **kwargs):
    """Make an API request with error handling."""
    try:
        with httpx.Client(timeout=120.0) as client:
            response = getattr(client, method)(f"{API_BASE}{endpoint}", **kwargs)
            response.raise_for_status()
            return response.json()
    except httpx.ConnectError:
        st.error("❌ Cannot connect to the API. Make sure the backend is running on port 8000.")
        return None
    except httpx.HTTPStatusError as e:
        detail = e.response.json().get("detail", str(e)) if e.response.headers.get("content-type", "").startswith("application/json") else str(e)
        st.error(f"❌ API Error: {detail}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error: {str(e)}")
        return None


def get_status_badge(status: str) -> str:
    """Generate HTML status badge."""
    css_class = {
        "READY": "status-ready",
        "ERROR": "status-error",
        "UPLOADED": "status-uploaded",
    }.get(status, "status-processing")
    return f'<span class="status-badge {css_class}">{status}</span>'


# ── Sidebar: Document Management ─────────────────────────────────

with st.sidebar:
    st.markdown("## 📁 Document Manager")
    st.markdown("---")

    # File Upload
    st.markdown("### Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "docx", "txt"],
        help="Supported formats: PDF, DOCX, TXT",
        key="file_uploader",
    )

    if uploaded_file:
        if st.button("📤 Upload & Process", use_container_width=True):
            with st.spinner("Uploading to S3..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                result = api_request("post", "/upload", files=files)
                if result:
                    st.success(f"✅ Uploaded: **{result['filename']}**")
                    st.info(f"Document ID: `{result['document_id']}`")
                    st.caption("Processing started in background. Refresh to check status.")
                    time.sleep(1)
                    st.rerun()

    st.markdown("---")

    # Document List
    st.markdown("### 📋 Documents")
    if st.button("🔄 Refresh", use_container_width=True, key="refresh_docs"):
        st.rerun()

    docs = api_request("get", "/documents")
    if docs:
        if len(docs) == 0:
            st.info("No documents uploaded yet.")
        else:
            for doc in docs:
                with st.container():
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**{doc['filename']}**")
                        st.markdown(
                            get_status_badge(doc["status"]),
                            unsafe_allow_html=True,
                        )
                        if doc["status"] == "READY":
                            st.caption(f"📦 {doc['chunk_count']} chunks")
                        elif doc["status"] == "ERROR":
                            st.caption(f"⚠️ {doc.get('error_message', 'Unknown error')}")
                    with col2:
                        if st.button("🗑️", key=f"del_{doc['document_id']}", help="Delete document"):
                            result = api_request("delete", f"/documents/{doc['document_id']}")
                            if result:
                                st.success("Deleted!")
                                time.sleep(0.5)
                                st.rerun()
                    st.markdown("---")

    # Health Check
    st.markdown("### 🏥 System Health")
    health = api_request("get", "/health")
    if health:
        for service, status in health.get("services", {}).items():
            icon = "🟢" if status in ("healthy", "configured") else "🔴"
            st.caption(f"{icon} **{service.upper()}**: {status}")


# ── Main Area: Research Interface ────────────────────────────────

# Header
st.markdown("""
<div class="main-header">
    <h1>🔬 Research Assistant</h1>
    <p>AI-powered research with hybrid retrieval, verification, and self-correction</p>
</div>
""", unsafe_allow_html=True)

# Query Input
st.markdown("### 💡 Ask a Research Question")

query = st.text_area(
    "Enter your research question",
    placeholder="e.g., What are the main findings about X in the uploaded documents?",
    height=100,
    label_visibility="collapsed",
)

col_btn1, col_btn2 = st.columns([1, 4])
with col_btn1:
    search_clicked = st.button("🔍 Research", use_container_width=True, type="primary")

if search_clicked and query:
    with st.spinner("🔬 Running research pipeline..."):
        progress = st.progress(0, text="Performing hybrid retrieval...")
        time.sleep(0.3)
        progress.progress(20, text="Research agent analyzing documents...")
        time.sleep(0.3)
        progress.progress(40, text="Generating answer via Groq LLM...")

        result = api_request("post", "/query", json={"query": query})

        if result:
            progress.progress(80, text="Verification agent checking answer...")
            time.sleep(0.3)
            progress.progress(100, text="Complete!")
            time.sleep(0.3)
            progress.empty()

            # Store result in session state
            st.session_state["last_result"] = result

# Display Results
if "last_result" in st.session_state:
    result = st.session_state["last_result"]

    # Metrics Row
    st.markdown("### 📊 Results")
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{result.get('retrieved_chunks', 0)}</h3>
            <p>Chunks Retrieved</p>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        status = result.get('verification_status', 'N/A')
        color = '#28a745' if status == 'PASS' else '#ffc107'
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: {color};">{status}</h3>
            <p>Verification</p>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{result.get('revision_count', 0)}</h3>
            <p>Revisions</p>
        </div>
        """, unsafe_allow_html=True)

    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{len(result.get('sources', []))}</h3>
            <p>Sources</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # Answer
    st.markdown(f"""
    <div class="answer-card">
        <h4 style="margin: 0 0 1rem 0; color: #333;">📝 Research Answer</h4>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(result.get("answer", "No answer generated."))

    # Verification Status
    verification_status = result.get("verification_status", "")
    verification_feedback = result.get("verification_feedback", "")

    if verification_status == "PASS":
        st.markdown(f"""
        <div class="verification-pass">
            <strong>✅ Verification Passed</strong><br>
            <small>{verification_feedback[:300]}</small>
        </div>
        """, unsafe_allow_html=True)
    elif verification_status == "NEEDS_REVISION":
        st.markdown(f"""
        <div class="verification-fail">
            <strong>⚠️ Verification Flagged Issues (after {result.get('revision_count', 0)} revisions)</strong><br>
            <small>{verification_feedback[:300]}</small>
        </div>
        """, unsafe_allow_html=True)

    # Sources
    if result.get("sources"):
        with st.expander("📚 Sources", expanded=False):
            for i, source in enumerate(result["sources"], 1):
                st.markdown(f"**{i}.** {source}")

elif not search_clicked:
    # Welcome state
    st.markdown("---")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("""
        #### 📤 1. Upload
        Upload PDF, DOCX, or TXT research documents via the sidebar.
        """)

    with col_b:
        st.markdown("""
        #### 🔍 2. Ask
        Type your research question above and hit **Research**.
        """)

    with col_c:
        st.markdown("""
        #### ✅ 3. Verified
        Get fact-checked answers with source citations and self-correction.
        """)

    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888; padding: 2rem;">
        <p style="font-size: 1.1rem;">
            Powered by <strong>LangGraph</strong> • <strong>Groq</strong> • <strong>AWS</strong>
        </p>
        <p style="font-size: 0.85rem;">
            Hybrid retrieval (Vector + BM25) · Research Agent · Verification Agent · Self-Correction
        </p>
    </div>
    """, unsafe_allow_html=True)
