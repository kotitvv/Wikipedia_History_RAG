"""
app.py  —  Stage 4: Streamlit RAG Chat UI
Wikipedia History RAG Agent  (v2)

Run (local only):
    streamlit run app.py

Run (LAN access — any device on your network):
    streamlit run app.py --server.address=0.0.0.0 --server.port=8501

Improvements v2:
  - Cleaner source cards: Article → Section header, no raw chunk text clutter
  - Autocomplete: type 3+ chars → see matching article titles instantly
  - Images use improved relevance scoring (painting over church-interior)
"""
import streamlit as st
import time
import re
import html as html_lib
from rag_engine import ask, load_resources, search

try:
    from image_fetcher import get_images_for_chunks, _build_path_index
    IMAGES_ENABLED = True
except Exception:
    IMAGES_ENABLED = False

# ── Answer formatter ──────────────────────────────────────────────────────────
def format_answer(text: str) -> str:
    lines = text.split("\n")
    out, prev_was_bullet = [], False
    for line in lines:
        stripped = line.strip()
        is_bullet = bool(re.match(r'^[•·‣▪▸–\-]\s+', stripped))
        if re.match(r'^[•·‣▪▸]\s+', stripped):
            stripped = "- " + re.sub(r'^[•·‣▪▸]\s+', '', stripped)
            is_bullet = True
        if is_bullet and not prev_was_bullet and out:
            out.append("")
        out.append(stripped)
        prev_was_bullet = is_bullet
    return "\n".join(out)

# ── Autocomplete helpers ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Building article title index...")
def get_article_titles() -> list[str]:
    """
    Return a list of article titles from the FAISS metadata.
    Used for autocomplete suggestions.  Cached once per session.
    """
    try:
        import pickle, os
        META_PATH = r"C:\PROJECTS\rag-agent-project\bm25_meta.pkl"
        if os.path.exists(META_PATH):
            with open(META_PATH, "rb") as f:
                meta = pickle.load(f)
            # bm25_meta.pkl has list of dicts with 'title' key
            seen, titles = set(), []
            for m in meta:
                t = m.get("title", "")
                if t and t not in seen:
                    seen.add(t)
                    titles.append(t.replace("_", " "))
            return sorted(titles)
    except Exception:
        pass
    # Fallback: extract from FAISS meta (slower)
    try:
        import pickle, os
        META_PATH = r"C:\PROJECTS\rag-agent-project\faiss_meta.pkl"
        if os.path.exists(META_PATH):
            with open(META_PATH, "rb") as f:
                meta = pickle.load(f)
            seen, titles = set(), []
            for m in meta:
                t = m.get("title", "")
                if t and t not in seen:
                    seen.add(t)
                    titles.append(t.replace("_", " "))
            return sorted(titles)
    except Exception:
        return []

def suggest_titles(query: str, titles: list[str], max_n: int = 6) -> list[str]:
    """Return article titles that match all words in the query (case-insensitive)."""
    if not query or len(query) < 3:
        return []
    words = [w.lower() for w in query.split() if len(w) >= 2]
    if not words:
        return []
    matches = [t for t in titles if all(w in t.lower() for w in words)]
    return matches[:max_n]

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wikipedia History RAG",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Source card — cleaner v2 ── */
    .source-card {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.85rem;
        line-height: 1.6;
    }
    .source-header {
        display: flex;
        align-items: baseline;
        gap: 8px;
        flex-wrap: wrap;
    }
    .source-num {
        color: #6c7086;
        font-size: 0.75rem;
        font-weight: 700;
        min-width: 22px;
    }
    .source-title {
        color: #cba6f7;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .source-arrow {
        color: #6c7086;
        font-size: 0.78rem;
    }
    .source-section {
        color: #89b4fa;
        font-size: 0.80rem;
    }
    .source-score {
        color: #a6e3a1;
        font-size: 0.72rem;
        margin-left: auto;
        white-space: nowrap;
    }
    .source-snippet {
        color: #9399b2;
        font-size: 0.78rem;
        margin-top: 5px;
        line-height: 1.45;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    /* ── Autocomplete box ── */
    .autocomplete-btn {
        background: #1e1e2e !important;
        border: 1px solid #313244 !important;
        color: #cdd6f4 !important;
        border-radius: 6px !important;
        text-align: left !important;
        padding: 4px 10px !important;
        font-size: 0.82rem !important;
        margin: 2px 0 !important;
    }
    .stChatMessage { border-radius: 10px; }
    div[data-testid="stSidebarContent"] { background: #11111b; }
</style>
""", unsafe_allow_html=True)

# ── Load resources ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading RAG indexes (first run ~30s)...")
def get_resources():
    return load_resources()

try:
    get_resources()
    resources_ok = True
except Exception as e:
    resources_ok = False
    st.error(f"Failed to load indexes: {e}")

# Load article title list for autocomplete (uses bm25_meta.pkl, lightweight)
article_titles = get_article_titles()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📜 History RAG")
    st.caption("Wikipedia History · 224,313 articles · 6.7M chunks")
    st.divider()

    st.subheader("⚙️ Settings")
    top_k        = st.slider("Results to retrieve", 3, 10, 5)
    show_sources = st.toggle("Show source cards", value=True)
    show_scores  = st.toggle("Show relevance scores", value=False)
    show_snippet = st.toggle("Show text snippet in cards", value=False,
                             help="Show a 2-line text preview in each source card")
    show_images  = st.toggle("Show article images", value=True,
                             disabled=not IMAGES_ENABLED,
                             help="Requires libzim" if not IMAGES_ENABLED else "")

    st.divider()
    st.subheader("💡 Example queries")
    examples = [
        "Who was Julius Caesar?",
        "What caused World War I?",
        "Tell me about the Roman Empire",
        "Who was Cleopatra?",
        "What was the French Revolution?",
        "Explain the fall of Constantinople",
        "Who invented the printing press?",
        "What was the Black Death?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, type="secondary"):
            st.session_state.example_query = ex

    st.divider()
    st.caption("🔍 FAISS semantic + keyword re-ranking")
    st.caption("🤖 Ollama llama3.2 (local)")
    if article_titles:
        st.caption(f"📚 {len(article_titles):,} article titles indexed")

# ── Chat state ────────────────────────────────────────────────────────────────
if "messages"      not in st.session_state: st.session_state.messages      = []
if "example_query" not in st.session_state: st.session_state.example_query = None
if "ac_query"      not in st.session_state: st.session_state.ac_query      = ""

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("📜 Wikipedia History RAG Agent")
st.caption("Ask anything about history — powered by Wikipedia + local Ollama")

# ── Source card renderer ──────────────────────────────────────────────────────
def render_source_card(i: int, src: dict, show_score: bool, show_snip: bool):
    """
    Render a clean 'Article → Section' card.
    Improved v2: no raw text wall; optional 2-line snippet; score on right.
    """
    score_str  = f"<span class='source-score'>⬆ {src['combined_score']:.3f}</span>" if show_score else ""
    safe_title = html_lib.escape(src['title'].replace("_", " "))
    safe_sec   = html_lib.escape(src['section'].replace("_", " "))

    # Only show section if it's different from the article title
    if safe_sec.lower() == safe_title.lower():
        section_part = ""
    else:
        section_part = f"<span class='source-arrow'>›</span><span class='source-section'>{safe_sec}</span>"

    snippet_part = ""
    if show_snip and src.get("text"):
        # First 160 chars of clean text
        clean = re.sub(r'\s+', ' ', src['text'].strip())[:160]
        snippet_part = f"<div class='source-snippet'>{html_lib.escape(clean)}…</div>"

    st.markdown(f"""
    <div class='source-card'>
      <div class='source-header'>
        <span class='source-num'>[{i}]</span>
        <span class='source-title'>{safe_title}</span>
        {section_part}
        {score_str}
      </div>
      {snippet_part}
    </div>
    """, unsafe_allow_html=True)

# ── Replay chat history ───────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        content = format_answer(msg["content"]) if msg["role"] == "assistant" else msg["content"]
        st.markdown(content)
        if msg["role"] == "assistant" and show_images and msg.get("images"):
            imgs = msg["images"]
            cols = st.columns(len(imgs))
            for col, img in zip(cols, imgs):
                with col:
                    st.image(img["data_uri"],
                             caption=img["article_title"].replace("_", " "),
                             use_container_width=True)
        if msg["role"] == "assistant" and show_sources and msg.get("sources"):
            with st.expander(f"📚 Sources ({len(msg['sources'])} articles)", expanded=False):
                for i, src in enumerate(msg["sources"], 1):
                    render_source_card(i, src, show_scores, show_snippet)

# ── Autocomplete ──────────────────────────────────────────────────────────────
# Show matching article titles ABOVE the chat input as clickable chips
autocomplete_query = st.session_state.ac_query
if autocomplete_query and len(autocomplete_query) >= 3 and article_titles:
    suggestions = suggest_titles(autocomplete_query, article_titles)
    if suggestions:
        st.markdown("**🔎 Matching articles — click to search:**")
        cols = st.columns(min(len(suggestions), 3))
        for idx, sug in enumerate(suggestions):
            col = cols[idx % 3]
            with col:
                if st.button(sug, key=f"ac_{idx}", use_container_width=True):
                    st.session_state.example_query = sug
                    st.session_state.ac_query = ""
                    st.rerun()

# ── Autocomplete input box ────────────────────────────────────────────────────
with st.expander("🔍 Browse articles (type to search titles)", expanded=False):
    ac_input = st.text_input(
        "Article title search",
        value=st.session_state.ac_query,
        placeholder="e.g. cleopatra, roman empire, world war",
        label_visibility="collapsed",
        key="ac_input_box",
    )
    if ac_input != st.session_state.ac_query:
        st.session_state.ac_query = ac_input
        st.rerun()

# ── Determine prompt ──────────────────────────────────────────────────────────
if st.session_state.example_query:
    prompt = st.session_state.example_query
    st.session_state.example_query = None
else:
    prompt = st.chat_input("Ask a history question...")

# ── Process query ─────────────────────────────────────────────────────────────
if prompt and resources_ok:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching 6.7M chunks..."):
            t0 = time.time()
            chunks = search(prompt)
            search_time = time.time() - t0

        if not chunks:
            answer = "I couldn't find relevant information for that query."
            st.markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": [], "images": []})
        else:
            if show_sources:
                with st.expander(f"📚 Sources ({len(chunks)} articles) — {search_time:.2f}s",
                                 expanded=True):
                    for i, src in enumerate(chunks, 1):
                        render_source_card(i, src, show_scores, show_snippet)

            from rag_engine import generate
            answer_placeholder = st.empty()
            full_answer = ""

            with st.spinner("🤖 Generating answer..."):
                try:
                    for token in generate(prompt, chunks, stream=True):
                        full_answer += token
                        answer_placeholder.markdown(format_answer(full_answer) + "▌")
                    answer_placeholder.markdown(format_answer(full_answer))
                except Exception as e:
                    full_answer = f"⚠️ Generation error: {e}"
                    answer_placeholder.markdown(full_answer)

            article_images = []
            if IMAGES_ENABLED and show_images:
                with st.spinner("🖼️ Loading images..."):
                    try:
                        article_images = get_images_for_chunks(
                            chunks, max_images=2, query=prompt)
                    except Exception:
                        article_images = []

            if article_images:
                cols = st.columns(len(article_images))
                for col, img in zip(cols, article_images):
                    with col:
                        st.image(img["data_uri"],
                                 caption=img["article_title"].replace("_", " "),
                                 use_container_width=True)

            st.session_state.messages.append({
                "role":    "assistant",
                "content": full_answer,
                "sources": chunks,
                "images":  article_images,
            })

elif prompt and not resources_ok:
    st.error("RAG indexes not loaded. Check faiss_index.bin and faiss_meta.pkl exist.")

# ── Clear chat ────────────────────────────────────────────────────────────────
if st.session_state.messages:
    if st.button("🗑️ Clear chat", type="secondary"):
        st.session_state.messages = []
        st.rerun()
