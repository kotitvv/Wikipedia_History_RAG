"""
build_database.py  —  Stage 3: RAG Database Builder  v4
OPTIMIZED: FAISS ONLY — no BM25 during build (run build_bm25.py after)
  - Maximum speed: no BM25 memory pressure
  - FAISS checkpoint every 5,000 articles
  - Single encode() call per 5,000-article batch
  - Checkpoint/resume supported
  - All 7 chunking methods included
"""
import os, json, time, pickle
import numpy as np
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import faiss
import libzim

ZIM_PATH        = r"C:\Study and work\Wikipedia Zim Dumps\wikipedia_en_history_maxi_2026-07.zim"
PROJECT_DIR     = r"C:\PROJECTS\rag-agent-project"
FAISS_PATH      = os.path.join(PROJECT_DIR, "faiss_index.bin")
FAISS_META_PATH = os.path.join(PROJECT_DIR, "faiss_meta.pkl")
CHECKPOINT_PATH = os.path.join(PROJECT_DIR, "checkpoint.json")

CHUNK_SIZE      = 500
ENCODE_BATCH    = 512
SAVE_EVERY      = 5000
STATUS_EVERY    = 5000
EMBED_DIM       = 384
EMBED_MODEL     = "all-MiniLM-L6-v2"

# ── Checkpoint ────────────────────────────────────────────────────────────────

def load_checkpoint():
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r") as f:
            data = json.load(f)
        print(f"[RESUME] Checkpoint found — resuming from article {data['last_article_idx']:,}")
        return data["last_article_idx"]
    return 0

def save_checkpoint(article_idx):
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump({"last_article_idx": article_idx, "saved_at": time.time()}, f)

# ── FAISS ─────────────────────────────────────────────────────────────────────

def load_or_create_faiss(start_idx):
    if start_idx > 0 and os.path.exists(FAISS_PATH) and os.path.exists(FAISS_META_PATH):
        print("      Loading existing FAISS index...")
        index = faiss.read_index(FAISS_PATH)
        with open(FAISS_META_PATH, "rb") as f:
            meta = pickle.load(f)
        print(f"      FAISS loaded: {index.ntotal:,} vectors")
        return index, meta
    index = faiss.IndexFlatIP(EMBED_DIM)
    print("      New FAISS index created ✓")
    return index, []

def save_faiss(index, meta):
    faiss.write_index(index, FAISS_PATH)
    with open(FAISS_META_PATH, "wb") as f:
        pickle.dump(meta, f)

# ── Status banner ─────────────────────────────────────────────────────────────

def print_status(article_num, total_articles, total_chunks, batch_chunks, t_start, start_idx):
    elapsed   = time.time() - t_start
    done      = article_num - start_idx
    rate      = done / elapsed if elapsed > 0 else 1
    remaining = total_articles - article_num
    eta_sec   = remaining / rate if rate > 0 else 0
    pct       = article_num / total_articles * 100
    filled    = int(pct / 100 * 40)
    bar       = "█" * filled + "░" * (40 - filled)
    el_str    = time.strftime("%H:%M:%S", time.gmtime(elapsed))
    eta_str   = time.strftime("%H:%M:%S", time.gmtime(eta_sec))
    faiss_mb  = total_chunks * EMBED_DIM * 4 / 1024 / 1024
    faiss_str = f"~{faiss_mb:.0f} MB" if faiss_mb < 1024 else f"~{faiss_mb/1024:.2f} GB"
    print()
    print("  ┌─────────────────────────────────────────────────────────┐")
    print(f"  │         PROGRESS UPDATE — Article {article_num:,}              │")
    print("  ├─────────────────────────────────────────────────────────┤")
    print(f"  │  Progress   : [{bar}] {pct:5.1f}%  │")
    print(f"  │  Articles   : {article_num:>10,}  of  {total_articles:>10,}          │")
    print(f"  │  Remaining  : {remaining:>10,}  articles                      │")
    print(f"  │  Chunks     : {total_chunks:>10,}  total  ({batch_chunks:,} this batch)  │")
    print(f"  │  Speed      : {rate:>10.1f}  articles / second             │")
    print(f"  │  Elapsed    : {el_str:>10}                                │")
    print(f"  │  ETA        : {eta_str:>10}  remaining                     │")
    print("  ├─────────────────────────────────────────────────────────┤")
    print(f"  │  FAISS      : {faiss_str:<43} │")
    print(f"  │  Checkpoint : saved at article {article_num:,}                  │")
    print("  └─────────────────────────────────────────────────────────┘")
    print()

# ── Chunking (all 7 methods) ──────────────────────────────────────────────────

def is_navbox(table):
    classes = table.get("class", [])
    if isinstance(classes, str): classes = classes.split()
    return any("navbox" in c.lower() for c in classes)

def has_nested_table(table):
    return bool(table.find("table"))

def extract_table_chunks(table):
    if is_navbox(table): return []
    if has_nested_table(table): return []
    rows = table.find_all("tr")
    if not rows: return []
    headers, data_rows, header_found = [], [], False
    for row in rows:
        cells = row.find_all(["th", "td"])
        if not header_found and len(cells) > 1:
            headers = [c.get_text(separator=" ", strip=True) for c in cells]
            header_found = True
        elif header_found:
            data_rows.append(cells)
    if not headers:
        data_rows = [row.find_all(["th", "td"]) for row in rows]
    chunks = []
    for cells in data_rows:
        if not cells: continue
        parts = []
        for i, cell in enumerate(cells):
            text = cell.get_text(separator=" ", strip=True)
            if not text: continue
            if i < len(headers) and headers[i]:
                parts.append(f"{headers[i]}: {text}")
            else:
                parts.append(text)
        if parts:
            row_text = " | ".join(parts)
            if len(row_text.split()) >= 4:
                chunks.append(row_text)
    return chunks

def chunk_article(title, html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["script", "style"]): tag.decompose()
    chunks, current_section, current_words = [], "Introduction", []

    def flush():
        text = " ".join(current_words).strip()
        if len(text.split()) >= 30:
            chunks.append({"text": text, "title": title,
                           "section": current_section, "type": "text"})
        current_words.clear()

    for element in soup.find_all(["h1","h2","h3","h4","p","ul","ol","table"]):
        tag = element.name
        if tag in ("h1","h2","h3","h4"):
            flush(); current_section = element.get_text(strip=True)
        elif tag == "p":
            text = element.get_text(separator=" ", strip=True)
            if text:
                current_words.extend(text.split())
                if len(current_words) >= CHUNK_SIZE: flush()
        elif tag in ("ul","ol"):
            items = [li.get_text(separator=" ", strip=True) for li in element.find_all("li")]
            items = [i for i in items if i]
            if items:
                current_words.extend("; ".join(items).split())
                if len(current_words) >= CHUNK_SIZE: flush()
        elif tag == "table":
            flush()
            for tc in extract_table_chunks(element):
                chunks.append({"text": f"[Table in {current_section}] {tc}",
                               "title": title, "section": current_section, "type": "table"})
    flush()
    return chunks

# ── Embed + add to FAISS ──────────────────────────────────────────────────────

def embed_and_add(model, index, faiss_meta, pending_texts, pending_metas, total_chunks):
    embeddings = model.encode(
        pending_texts, batch_size=ENCODE_BATCH,
        convert_to_numpy=True, show_progress_bar=False,
        normalize_embeddings=True
    ).astype("float32")
    index.add(embeddings)
    for j, (text, meta) in enumerate(zip(pending_texts, pending_metas)):
        chunk_id = f"{meta['title']}__chunk_{total_chunks + j}"
        faiss_meta.append({
            "id":      chunk_id,
            "title":   meta["title"],
            "section": meta["section"],
            "type":    meta["type"],
            "text":    text,
        })
    return total_chunks + len(pending_texts)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 62)
    print("  RAG DATABASE BUILDER  —  Stage 3  v4  (FAISS only)")
    print("  BM25: run build_bm25.py separately after this completes")
    print("=" * 62)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[1/4] Loading embedding model: {EMBED_MODEL}")
    print(f"      Device: {device.upper()}")
    model = SentenceTransformer(EMBED_MODEL, device=device)
    print("      Model loaded ✓")

    print(f"\n[2/4] Opening ZIM file...")
    zim = libzim.Archive(ZIM_PATH)
    total_entries  = zim.entry_count
    total_articles = zim.article_count
    print(f"      Total entries : {total_entries:,}")
    print(f"      HTML articles : {total_articles:,}")

    print(f"\n[3/4] Loading FAISS index...")
    start_idx = load_checkpoint()
    if start_idx == 0:
        print("      Starting fresh from article 0")
    index, faiss_meta = load_or_create_faiss(start_idx)

    print(f"\n[4/4] Processing articles...")
    print(f"      (FAISS checkpoint every {SAVE_EVERY:,} articles)\n")

    article_num, total_chunks = 0, index.ntotal
    pending_texts, pending_metas = [], []
    t_start = time.time()

    try:
        for i in range(total_entries):
            entry = zim._get_entry_by_id(i)
            item  = entry.get_item()
            if "text/html" not in str(item.mimetype): continue
            article_num += 1
            if article_num <= start_idx: continue

            title  = str(entry.path)
            html   = bytes(item.content).decode("utf-8", errors="ignore")
            chunks = chunk_article(title, html)
            if not chunks: continue

            for c in chunks:
                pending_texts.append(c["text"])
                pending_metas.append(c)

            is_checkpoint = (article_num % SAVE_EVERY == 0 or article_num == total_articles)

            if is_checkpoint and pending_texts:
                batch_count  = len(pending_texts)
                total_chunks = embed_and_add(model, index, faiss_meta,
                                             pending_texts, pending_metas, total_chunks)
                save_faiss(index, faiss_meta)
                save_checkpoint(article_num)
                print_status(article_num, total_articles, total_chunks,
                             batch_count, t_start, start_idx)
                pending_texts.clear()
                pending_metas.clear()

    except KeyboardInterrupt:
        print("\n\n[STOPPED] Ctrl+C — saving FAISS checkpoint...")
        if pending_texts:
            total_chunks = embed_and_add(model, index, faiss_meta,
                                         pending_texts, pending_metas, total_chunks)
        save_faiss(index, faiss_meta)
        save_checkpoint(article_num)
        print(f"[STOPPED] Saved at article {article_num:,}. Run again to resume.")
        return

    if os.path.exists(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)

    elapsed = time.time() - t_start
    print()
    print("  ╔══════════════════════════════════════════════════════════╗")
    print("  ║         STAGE 3 COMPLETE  — FAISS built!                ║")
    print("  ╠══════════════════════════════════════════════════════════╣")
    print(f"  ║  Articles processed : {article_num:<10,}                        ║")
    print(f"  ║  Total chunks       : {total_chunks:<10,}                        ║")
    print(f"  ║  FAISS index        : faiss_index.bin                   ║")
    print(f"  ║  FAISS metadata     : faiss_meta.pkl                    ║")
    print(f"  ║  Total time         : {time.strftime('%H:%M:%S', time.gmtime(elapsed)):<10}                        ║")
    print("  ╠══════════════════════════════════════════════════════════╣")
    print("  ║  NEXT STEP: python build_bm25.py                        ║")
    print("  ╚══════════════════════════════════════════════════════════╝")

if __name__ == "__main__":
    main()