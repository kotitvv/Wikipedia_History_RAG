"""
rag_engine.py  —  Stage 4: RAG Retrieval Engine
Hybrid search: FAISS semantic + keyword re-ranking + Ollama generation

Search pipeline:
  1. Embed query with all-MiniLM-L6-v2 (GPU)
  2. FAISS top-100 semantic search  (increased for better diversity)
  3. Deduplicate: same normalized title → keep highest-scoring chunk only
  4. Deduplicate: same first-150-chars text → skip near-copies
  5. Keyword re-rank: boost chunks containing query keywords
  6. Return top-k chunks as context
  7. Generate answer via Ollama (llama3.2)
"""
import os, pickle, re
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import requests
import json

PROJECT_DIR     = r"C:\PROJECTS\rag-agent-project"
FAISS_PATH      = os.path.join(PROJECT_DIR, "faiss_index.bin")
FAISS_META_PATH = os.path.join(PROJECT_DIR, "faiss_meta.pkl")

EMBED_MODEL     = "all-MiniLM-L6-v2"
EMBED_DIM       = 384
FAISS_TOP_K     = 100   # wider net → better after deduplication
RERANK_TOP_K    = 5     # final results returned
OLLAMA_URL      = "http://localhost:11434/api/generate"
OLLAMA_MODEL    = "llama3.2"

# Relevance gate: if the best FAISS cosine score is below this, the query is
# treated as off-topic and no sources / answer are produced.
# Tune with:  python rag_engine.py "your query"  (prints best score)
MIN_SEMANTIC_SCORE = 0.30
STRONG_SCORE       = 0.55   # at/above this the semantic match alone is trusted
MAX_KEYWORD_BOOST  = 0.50   # cap so keyword hits cannot rescue weak chunks
TITLE_INDEX_PATH   = os.path.join(PROJECT_DIR, "title_index_cache.pkl")
EXACT_TITLE_CHUNKS = 3      # chunks pulled from an article whose title == the query
MAX_PER_TITLE_IDX  = 8      # chunk ids remembered per article title

# Sections that are rarely useful as an answer source
LOW_VALUE_SECTIONS = {
    "similar or related works", "further reading", "see also", "references",
    "external links", "bibliography", "notes", "footnotes", "sources",
    "in popular culture", "gallery", "multimedia", "citations",
}

# ── Singleton loader ──────────────────────────────────────────────────────────

_model      = None
_index      = None
_faiss_meta = None

def load_resources():
    global _model, _index, _faiss_meta
    if _model is not None:
        return _model, _index, _faiss_meta

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[RAG] Loading embedding model ({device.upper()})...")
    _model = SentenceTransformer(EMBED_MODEL, device=device)

    print(f"[RAG] Loading FAISS index...")
    _index = faiss.read_index(FAISS_PATH)
    print(f"[RAG] FAISS: {_index.ntotal:,} vectors")

    print(f"[RAG] Loading FAISS metadata...")
    with open(FAISS_META_PATH, "rb") as f:
        _faiss_meta = pickle.load(f)
    print(f"[RAG] Metadata: {len(_faiss_meta):,} chunks")
    print(f"[RAG] Ready ✓")

    return _model, _index, _faiss_meta

# ── Query normalisation ───────────────────────────────────────────────────────

ALIASES = [
    (re.compile(r"\b(second world war|world war (?:ii|2|two)|ww ?2|wwii)\b", re.I), "World War II"),
    (re.compile(r"\b(first world war|great war|world war (?:i|1|one)|ww ?1|wwi)\b", re.I), "World War I"),
]
LEAD_PHRASE = re.compile(
    r"^\s*(?:who (?:was|is|were)|what (?:was|is|were|caused)|tell me about|"
    r"explain|describe|give me|what happened (?:in|during|at))\s+(?:the\s+)?", re.I)

def canonical_query(q: str) -> str:
    """Map aliases like 'second world war' -> 'World War II' and strip '?'."""
    out = q.strip().rstrip("?.! ")
    for pat, repl in ALIASES:
        out = pat.sub(repl, out)
    return out

def title_candidates(q: str) -> list[str]:
    """Possible exact article titles hidden inside the query."""
    c = canonical_query(q)
    stripped = LEAD_PHRASE.sub("", c).strip()
    outs = []
    for t in (c, stripped):
        n = normalize_title(t)
        if n and n not in outs:
            outs.append(n)
    return outs

_title_index = None
def get_title_index(faiss_meta):
    """normalized title -> first few chunk ids. Built once, cached to disk."""
    global _title_index
    if _title_index is not None:
        return _title_index
    if os.path.exists(TITLE_INDEX_PATH):
        with open(TITLE_INDEX_PATH, "rb") as f:
            _title_index = pickle.load(f)
        return _title_index
    print("[RAG] Building title index (one-time)...")
    idx = {}
    for i, m in enumerate(faiss_meta):
        t = normalize_title(m["title"])
        lst = idx.setdefault(t, [])
        if len(lst) < MAX_PER_TITLE_IDX:
            lst.append(i)
    _title_index = idx
    with open(TITLE_INDEX_PATH, "wb") as f:
        pickle.dump(idx, f)
    return _title_index

# ── Typo correction (word level, vocabulary = words used in article titles) ──

_vocab = None
def _get_vocab(tindex):
    global _vocab
    if _vocab is None:
        from collections import Counter
        cnt = Counter()
        for t in tindex:
            for w in re.findall(r"[a-z]+", t):
                cnt[w] += 1
        by_letter = {}
        for w, n in cnt.items():
            if n >= 20 and len(w) >= 4:          # common, well-spelled words only
                by_letter.setdefault(w[0], []).append(w)
        _vocab = (cnt, by_letter)
    return _vocab

def correct_typos(query: str, tindex) -> str:
    """'Secod world war' -> 'Second world war'. Only touches rare/unknown words."""
    import difflib
    cnt, by_letter = _get_vocab(tindex)
    out = []
    for tok in query.split():
        core = re.sub(r"[^A-Za-z]", "", tok)
        low = core.lower()
        if len(low) >= 4 and cnt.get(low, 0) <= 1:
            pool = [w for w in by_letter.get(low[0], []) if abs(len(w) - len(low)) <= 2]
            m = difflib.get_close_matches(low, pool, n=1, cutoff=0.82)
            if m:
                fixed = m[0].capitalize() if core[:1].isupper() else m[0]
                tok = tok.replace(core, fixed)
        out.append(tok)
    return " ".join(out)

# ── Deduplication helpers ─────────────────────────────────────────────────────

def normalize_title(title: str) -> str:
    """Normalize article title for deduplication.
    'History_of_ancient_egypt', 'History_of_Ancient_Egypt',
    'History of Ancient Egypt' → all become 'history of ancient egypt'
    """
    return title.lower().replace("_", " ").strip()

def text_fingerprint(text: str) -> str:
    """First 150 chars of text, lowercased and whitespace-collapsed.
    Used to detect near-identical chunk text from duplicate articles.
    """
    snippet = re.sub(r'\s+', ' ', text.strip().lower())
    return snippet[:150]

def deduplicate(candidates: list[dict]) -> list[dict]:
    """
    Remove near-duplicate chunks from FAISS results.

    Two deduplication passes (candidates already sorted best-first):
      1. Title deduplication: keep only the best chunk per normalized title.
         Handles: History_of_ancient_egypt / History_of_Ancient_Egypt / etc.
      2. Text deduplication: skip chunks whose opening 150 chars match a
         chunk already selected.  Handles: same text verbatim in multiple
         articles (e.g. infoboxes, lead paragraphs copied across variants).
    """
    seen_titles = {}    # normalized_title → best score already accepted
    seen_texts  = set() # text fingerprints already accepted
    exact_count = {}    # exact-title article -> chunks kept

    unique = []
    for c in candidates:
        norm_title = normalize_title(c["title"])
        t_fp       = text_fingerprint(c["text"])

        # Exact-title article: keep several different chunks for overview answers
        if c.get("exact"):
            if t_fp in seen_texts or exact_count.get(norm_title, 0) >= EXACT_TITLE_CHUNKS:
                continue
            exact_count[norm_title] = exact_count.get(norm_title, 0) + 1
            seen_texts.add(t_fp)
            unique.append(c)
            continue

        # Skip if we already have a chunk from this (normalized) article
        if norm_title in seen_titles:
            continue

        # Skip if this chunk's text is near-identical to one already kept
        if t_fp in seen_texts:
            continue

        seen_titles[norm_title] = c["semantic_score"]
        seen_texts.add(t_fp)
        unique.append(c)

    return unique

# ── Keyword re-ranker ─────────────────────────────────────────────────────────

STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","of","in","on","at",
    "to","for","with","by","from","and","or","but","not","it",
    "its","this","that","these","those","what","which","who",
    "when","where","how","why","about","into","through","during",
    "tell","me","explain","describe","give","list","show","find",
}

def keyword_score(text: str, section: str, query_words: list[str]) -> float:
    """
    Score a chunk by keyword overlap.
    - Body text match: 1 point per keyword found
    - Section header match: 2 bonus points per keyword found in section name
      (rewards chunks whose section title directly matches the query)
    """
    text_lower    = text.lower()
    section_lower = section.lower()
    body_hits    = sum(1   for w in query_words if w in text_lower)
    section_hits = sum(2.0 for w in query_words if w in section_lower)
    return body_hits + section_hits

def rerank(candidates: list[dict], query: str, top_k: int) -> list[dict]:
    """Re-rank deduplicated candidates by keyword overlap, return top_k."""
    query_words = [w for w in re.findall(r'\b\w+\b', canonical_query(query).lower())
                   if w not in STOPWORDS and len(w) > 2]

    for c in candidates:
        ks = keyword_score(c["text"], c["section"], query_words)
        c["keyword_score"]  = ks
        # Combined score: semantic (0–1) + keyword boost
        # Weight 0.2 per keyword hit so a strong section title match
        # can pull the right chunk up over a semantically similar but
        # wrong-section chunk.
        title_l = c["title"].lower().replace("_", " ")
        t_hits  = sum(1 for w in query_words if w in title_l)
        title_boost = 0.4 * (t_hits / len(query_words)) if query_words else 0.0
        if c.get("exact"):
            title_boost += 0.6
        penalty = 0.3 if c["section"].lower().replace("_", " ").strip() in LOW_VALUE_SECTIONS else 0.0
        c["combined_score"] = (c["semantic_score"] + min(0.20 * ks, MAX_KEYWORD_BOOST)
                               + title_boost - penalty)

    candidates.sort(key=lambda x: x["combined_score"], reverse=True)
    return candidates[:top_k]

# ── Topic sanity check ────────────────────────────────────────────────────────

GENERIC_WORDS = STOPWORDS | {"history", "historical", "tell", "story", "about",
                             "events", "happened", "year", "years"}

def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w

def title_overlap(query: str, results: list[dict]) -> bool:
    """True if some content word of the query appears (whole word) in the title
    or section of a retrieved chunk. Off-topic queries (e.g. PowerShell) that
    only land on random nearest neighbours fail this test."""
    qwords = {_stem(w) for w in re.findall(r"[a-z0-9]+", canonical_query(query).lower())
              if len(w) >= 3 and w not in GENERIC_WORDS}
    if not qwords:
        return True
    for c in results:
        hay = (c["title"] + " " + c["section"]).lower().replace("_", " ")
        words = {_stem(w) for w in re.findall(r"[a-z0-9]+", hay)}
        if qwords & words:
            return True
    return False

# ── FAISS search ──────────────────────────────────────────────────────────────

def search(query: str, top_k: int = RERANK_TOP_K) -> list[dict]:
    model, index, faiss_meta = load_resources()
    tindex = get_title_index(faiss_meta)

    fixed = correct_typos(query, tindex)
    if fixed != query:
        print(f"[RAG] typo-corrected: {query!r} -> {fixed!r}")
        query = fixed

    # Embed the canonical query (short queries get a 'history' hint)
    canon = canonical_query(query)
    embed_text = canon if len(canon.split()) > 4 else canon + " history"
    q_vec = model.encode(
        [embed_text], convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # FAISS search — get top-100 semantic candidates
    scores, indices = index.search(q_vec, FAISS_TOP_K)
    best = float(scores[0][0])

    candidates, seen_ids = [], set()
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(faiss_meta):
            continue
        meta = faiss_meta[idx]
        seen_ids.add(int(idx))
        candidates.append({
            "text":           meta["text"],
            "title":          meta["title"],
            "section":        meta["section"],
            "type":           meta.get("type", "text"),
            "semantic_score": float(score),
            "faiss_idx":      int(idx),
        })

    # ── Exact-title injection ────────────────────────────────────────
    # If the query names an article ("World War II"), pull its own chunks in
    # even when FAISS ranked other articles' chunks higher.
    exact_found = False
    for t in title_candidates(query):
        ids = tindex.get(t)
        if not ids:
            continue
        exact_found = True
        for i in ids:
            vec = index.reconstruct(int(i))
            sem = float(np.dot(q_vec[0], vec))
            if i in seen_ids:
                for c in candidates:
                    if c["faiss_idx"] == i:
                        c["exact"] = True
                continue
            m = faiss_meta[i]
            candidates.append({
                "text": m["text"], "title": m["title"], "section": m["section"],
                "type": m.get("type", "text"), "semantic_score": sem,
                "faiss_idx": int(i), "exact": True,
            })
        break

    print(f"[RAG] best semantic = {best:.3f} (threshold {MIN_SEMANTIC_SCORE}) "
          f"| exact-title match: {exact_found}")

    # Relevance gate (an exact article-title match always passes)
    if best < MIN_SEMANTIC_SCORE and not exact_found:
        return []

    # Keep candidates sorted best-first so title/text dedup keeps the best copy
    candidates.sort(key=lambda x: x["semantic_score"], reverse=True)
    candidates = [c for c in deduplicate(candidates)
                  if c.get("exact") or c["semantic_score"] >= MIN_SEMANTIC_SCORE]
    if not candidates:
        return []

    results = rerank(candidates, query, top_k)

    # Second gate: weak-to-moderate semantic match AND no query word in any
    # retrieved title/section -> random nearest neighbours, treat as off-topic.
    if (not exact_found and best < STRONG_SCORE
            and not title_overlap(query, results)):
        print("[RAG] rejected: no query term found in any retrieved title/section")
        return []

    print("[RAG] top: " + " | ".join(f"{c['title'][:35]}" for c in results[:3]))
    return results

# ── Ollama generation ─────────────────────────────────────────────────────────

def build_prompt(query: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, c in enumerate(chunks, 1):
        source = f"{c['title']} — {c['section']}" if c['section'] != c['title'] else c['title']
        context_parts.append(f"SOURCE [{i}] ({source.replace('_', ' ')}):\n{c['text']}")
    context = "\n\n".join(context_parts)

    return f"""You are a history assistant answering from Wikipedia excerpts.
Rules:
- Answer the QUESTION in your own words, using the CONTEXT. Start with a plain sentence (no bullet).
- Cite sources inline as [1], [2] after the facts they support.
- NEVER copy the source headers or paste the context; do not list the sources.
- Do not write meta-commentary such as "the context does not define" or "not explicitly stated".
  If the context only covers part of the question, simply answer that part.
- Do not use outside knowledge and do not write code.
- Be concise but complete (a short paragraph, or a list when asked for events/timelines).
- Lists: markdown, each item starts with "- ". Timelines: "- **1939**: ..."

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

def generate(query: str, chunks: list[dict], stream: bool = True):
    """
    Generate answer via Ollama.
    If stream=True, yields text tokens as they arrive.
    If stream=False, returns full answer string.
    """
    prompt = build_prompt(query, chunks)

    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": stream,
        "options": {
            "temperature": 0.2,   # lower = more factual / less hallucination
            "num_predict": 600,   # slightly longer for detailed history answers
        }
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, stream=stream, timeout=120)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        err = "⚠️ Ollama is not running. Start it with: ollama serve"
        if stream:
            yield err
        else:
            return err
        return
    except Exception as e:
        err = f"⚠️ Ollama error: {e}"
        if stream:
            yield err
        else:
            return err
        return

    if stream:
        for line in resp.iter_lines():
            if line:
                try:
                    data = json.loads(line)
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done", False):
                        break
                except json.JSONDecodeError:
                    continue
    else:
        full = ""
        for line in resp.iter_lines():
            if line:
                try:
                    data = json.loads(line)
                    full += data.get("response", "")
                    if data.get("done", False):
                        break
                except json.JSONDecodeError:
                    continue
        return full

def ask(query: str, stream: bool = True):
    """
    Full RAG pipeline: search + generate.
    Returns (chunks, generator_or_string).
    """
    chunks = search(query)
    if not chunks:
        msg = ("That doesn't look like a history topic. Try asking about a "
               "person, event, era or place.")
        return chunks, (iter([msg]) if stream else msg)
    answer = generate(query, chunks, stream=stream)
    return chunks, answer

# ── CLI test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Who was Julius Caesar?"
    print(f"\nQuery: {query}\n")
    chunks, answer_gen = ask(query, stream=True)

    print("Sources:")
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}] {c['title']} — {c['section']}  (score: {c['combined_score']:.3f})")

    print("\nAnswer:")
    for token in answer_gen:
        print(token, end="", flush=True)
    print("\n")
