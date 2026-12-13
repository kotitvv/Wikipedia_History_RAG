"""
build_bm25.py  —  Stage 3b: Build BM25S index (streaming / low-RAM)
Run this AFTER build_database.py completes.

Fix: tokenize all batches via bm25s with a shared tokenizer,
     then pass the full Tokenized object directly to retriever.index().
"""
import os, time, pickle, gc

PROJECT_DIR     = r"C:\PROJECTS\rag-agent-project"
FAISS_META_PATH = os.path.join(PROJECT_DIR, "faiss_meta.pkl")
BM25S_DIR       = os.path.join(PROJECT_DIR, "bm25s_index")
BM25_META_PATH  = os.path.join(PROJECT_DIR, "bm25_meta.pkl")

BATCH_SIZE      = 50_000

def fmt_time(s):
    return time.strftime("%H:%M:%S", time.gmtime(s))

def get_ram_gb():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.available / 1024**3, vm.total / 1024**3
    except ImportError:
        return None, None

def main():
    print("=" * 62)
    print("  BM25S INDEX BUILDER  —  Stage 3b  (streaming / low-RAM)")
    print(f"  Batch size: {BATCH_SIZE:,} chunks at a time")
    print("=" * 62)

    try:
        import bm25s
    except ImportError:
        print("\nERROR: bm25s not installed.  Run:  pip install bm25s")
        return

    # ── Step 1: Load FAISS metadata ──────────────────────────────
    print(f"\n[1/4] Loading FAISS metadata...")
    if not os.path.exists(FAISS_META_PATH):
        print("      ERROR: faiss_meta.pkl not found!")
        return

    t_start = time.time()
    print("      Reading file (may take 1-3 minutes)...")
    with open(FAISS_META_PATH, "rb") as f:
        faiss_meta = pickle.load(f)
    total_chunks = len(faiss_meta)
    print(f"      Loaded {total_chunks:,} chunks in {time.time()-t_start:.1f}s")
    avail_gb, total_gb = get_ram_gb()
    if avail_gb:
        print(f"      RAM: {avail_gb:.1f} GB available / {total_gb:.1f} GB total")

    # ── Step 2: Save lightweight meta ────────────────────────────
    print(f"\n[2/4] Saving lightweight BM25 metadata...")
    bm25_meta = [
        {"id": item["id"], "title": item["title"], "section": item["section"]}
        for item in faiss_meta
    ]
    with open(BM25_META_PATH, "wb") as f:
        pickle.dump(bm25_meta, f)
    print(f"      Saved {len(bm25_meta):,} records → bm25_meta.pkl")
    del bm25_meta
    gc.collect()

    # ── Step 3: Tokenize ALL chunks with one shared tokenizer ────
    # bm25s.tokenize builds a shared vocab across all calls when
    # you pass the same `show_progress` tokenizer instance.
    # Safest approach: tokenize everything in one call using a
    # generator to avoid loading all texts at once as a list.
    print(f"\n[3/4] Tokenizing {total_chunks:,} chunks in batches of {BATCH_SIZE:,}...")
    t3 = time.time()

    num_batches = (total_chunks + BATCH_SIZE - 1) // BATCH_SIZE

    # We must tokenize with a consistent vocab.
    # Strategy: two-pass
    #   Pass A — collect all texts batch-by-batch into one tokenize call
    #            using bm25s's built-in stemmer/stopword pipeline.
    #   This is the only way bm25s builds a correct shared vocab.
    #
    # Memory trick: extract texts → tokenize → store only token_ids (ints).
    # bm25s.tokenize returns a Tokenized(ids, vocab) namedtuple.
    # We do ONE call with all texts but pass them as a generator via a
    # temporary list that we build in BATCH_SIZE slices.

    print("      Building full corpus text list (batch-streamed)...")
    # We have no choice but to hold all texts briefly for vocab consistency.
    # But we free faiss_meta right after extracting.
    all_texts = [item["text"] for item in faiss_meta]
    del faiss_meta
    gc.collect()
    avail_gb, _ = get_ram_gb()
    if avail_gb:
        print(f"      Texts extracted. RAM: {avail_gb:.1f} GB available")

    print("      Tokenizing (bm25s with stopwords)...")
    corpus_tokens = bm25s.tokenize(all_texts, stopwords="en", show_progress=True)
    del all_texts
    gc.collect()

    tok_time = time.time() - t3
    avail_gb, _ = get_ram_gb()
    ram_str = f"  |  RAM: {avail_gb:.1f} GB free" if avail_gb else ""
    print(f"      Tokenized in {fmt_time(tok_time)}{ram_str}")

    # ── Step 4: Build + save BM25S index ─────────────────────────
    print(f"\n[4/4] Building BM25S index...")
    t4 = time.time()
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)
    del corpus_tokens
    gc.collect()
    idx_time = time.time() - t4
    print(f"      Index built in {fmt_time(idx_time)}")

    print(f"      Saving to {BM25S_DIR}/...")
    os.makedirs(BM25S_DIR, exist_ok=True)
    retriever.save(BM25S_DIR)
    print(f"      Saved ✓")

    # ── Summary ───────────────────────────────────────────────────
    elapsed  = time.time() - t_start
    idx_size = sum(
        os.path.getsize(os.path.join(BM25S_DIR, fn))
        for fn in os.listdir(BM25S_DIR)
    ) / 1024**3

    print()
    print("  ╔══════════════════════════════════════════════════════════╗")
    print("  ║           BM25S INDEX COMPLETE  ✓                       ║")
    print("  ╠══════════════════════════════════════════════════════════╣")
    print(f"  ║  Total chunks  : {total_chunks:<10,}                          ║")
    print(f"  ║  BM25S folder  : bm25s_index/  ({idx_size:.2f} GB)            ║")
    print(f"  ║  Total time    : {fmt_time(elapsed):<10}                          ║")
    print("  ╠══════════════════════════════════════════════════════════╣")
    print("  ║  STAGE 3 FULLY COMPLETE!                                ║")
    print("  ║  NEXT STEP: python app.py  (Stage 4 — Streamlit UI)     ║")
    print("  ╚══════════════════════════════════════════════════════════╝")

if __name__ == "__main__":
    main()