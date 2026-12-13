"""
image_fetcher.py  --  Extract images from ZIM file for RAG answers

ZIM image path format:
  _assets_/0c70a452f799bfe840676ee341124611/Da_Vinci_Last_Supper_Milan.jpg

Improvements v2:
  - Path index saved to disk (path_index_cache.pkl) → loads in <1s on restart
  - Image search scores candidates: prefers art/painting/portrait filenames
    over church/gospel/generic filenames for better relevance
"""
import os, re, base64, hashlib, pickle

ZIM_PATH       = r"C:\Study and work\Wikipedia Zim Dumps\wikipedia_en_history_maxi_2026-07.zim"
CACHE_DIR      = r"C:\PROJECTS\rag-agent-project\image_cache"
PATH_INDEX_PKL = r"C:\PROJECTS\rag-agent-project\path_index_cache.pkl"   # NEW: disk cache
MIN_BYTES      = 8_000

# ── ZIM singleton ─────────────────────────────────────────────────────────────
_zim = None

def _get_zim():
    global _zim
    if _zim is not None:
        return _zim
    import libzim
    _zim = libzim.Archive(ZIM_PATH)
    return _zim

# ── Path index (built once, then cached to disk) ──────────────────────────────
_path_index  = None   # path -> entry_id
_asset_index = None   # lowercase_filename -> full_zim_path

def _build_path_index():
    """
    Build or load the path → entry_id index.

    v2: saves/loads from PATH_INDEX_PKL so subsequent restarts skip the
    ~30 second scan.  If the .pkl exists it loads in <1 second.
    """
    global _path_index, _asset_index
    if _path_index is not None:
        return _path_index

    # ── Try loading from disk cache first ──────────────────────────────
    if os.path.exists(PATH_INDEX_PKL):
        try:
            print("[image_fetcher] Loading path index from disk cache...")
            with open(PATH_INDEX_PKL, "rb") as f:
                saved = pickle.load(f)
            _path_index  = saved["path_index"]
            _asset_index = saved["asset_index"]
            print(f"[image_fetcher] Loaded: {len(_path_index):,} entries, "
                  f"{len(_asset_index):,} asset filenames  (instant ✓)")
            return _path_index
        except Exception as e:
            print(f"[image_fetcher] Cache read failed ({e}), rebuilding...")

    # ── Build from scratch (first run only) ────────────────────────────
    print("[image_fetcher] Building ZIM path index (one-time ~30s)...")
    zim = _get_zim()
    idx  = {}
    aidx = {}
    for i in range(zim.entry_count):
        try:
            entry = zim._get_entry_by_id(i)
            p = str(entry.path)
            idx[p] = i
            if p.startswith("_assets_/"):
                fname = p.split("/")[-1].lower()
                if fname not in aidx:
                    aidx[fname] = p
        except Exception:
            continue

    _path_index  = idx
    _asset_index = aidx

    # ── Save to disk so next restart is instant ────────────────────────
    try:
        with open(PATH_INDEX_PKL, "wb") as f:
            pickle.dump({"path_index": idx, "asset_index": aidx}, f)
        sz = os.path.getsize(PATH_INDEX_PKL) / 1024 / 1024
        print(f"[image_fetcher] Path index built and cached to disk "
              f"({sz:.1f} MB).  Future restarts will be instant.")
    except Exception as e:
        print(f"[image_fetcher] Warning: could not save path index cache: {e}")

    print(f"[image_fetcher] {len(idx):,} entries, {len(aidx):,} asset filenames")
    return _path_index

def _entry_id_for_path(path: str):
    return _build_path_index().get(path)

# ── Image relevance scorer ────────────────────────────────────────────────────

# Terms that strongly suggest a painting / artwork / portrait photograph
ARTWORK_SIGNALS = (
    "da_vinci", "davinci", "leonardo", "michelangelo", "raphael", "botticelli",
    "rembrandt", "caravaggio", "rubens", "painting", "portrait", "artwork",
    "masterpiece", "fresco", "canvas", "high_resolution", "detail",
    "museum", "uffizi", "louvre", "rijks",
)

# Terms that indicate an icon / church interior / generic illustration
DOWNRANK_SIGNALS = (
    "church", "cathedral", "chapel", "mosaic", "ceiling", "stained",
    "gospel", "illuminated", "manuscript", "bible", "codex",
    "icon", "icon_of", "coptic", "byzantine", "orthodox",
    "commons-logo", "wiktionary", "symbol_category", "open_access",
    "favicon", "flag_of", "wikisource",
)

def _image_relevance_score(zpath: str, query_kw: list[str]) -> float:
    """
    Score a ZIM asset path for relevance to the query.
    Higher = more likely to be the right image.

    Scoring:
      +3  per ARTWORK_SIGNAL present in filename
      +2  per query keyword present in filename
      -4  per DOWNRANK_SIGNAL present in filename
    """
    fname = zpath.split("/")[-1].lower()
    score = 0.0
    for sig in ARTWORK_SIGNALS:
        if sig in fname:
            score += 3.0
    for kw in query_kw:
        if len(kw) > 2 and kw.lower() in fname:
            score += 2.0
    for sig in DOWNRANK_SIGNALS:
        if sig in fname:
            score -= 4.0
    return score


# ── Asset keyword search ──────────────────────────────────────────────────────
def _search_assets_by_keywords(keywords: list[str]) -> list[str]:
    """Return ZIM asset paths whose filename contains ALL keywords."""
    _build_path_index()
    kw_lower = [k.lower() for k in keywords if len(k) > 2]
    if not kw_lower:
        return []
    matches = [zpath for fname, zpath in _asset_index.items()
               if all(k in fname for k in kw_lower)]
    matches.sort(key=lambda p: len(p.split("/")[-1]))
    return matches

# ── Disk image cache ──────────────────────────────────────────────────────────
def _cache_key(path: str) -> str:
    return os.path.join(CACHE_DIR, hashlib.md5(path.encode()).hexdigest())

def _cache_get(path: str):
    p = _cache_key(path)
    if os.path.exists(p):
        data = open(p, "rb").read()
        nl = data.find(b"\n")
        if nl > 0:
            return data[nl+1:], data[:nl].decode()
    return None, None

def _cache_set(path: str, data: bytes, mime: str):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(_cache_key(path), "wb") as f:
        f.write(mime.encode() + b"\n" + data)

# ── Read one ZIM entry ────────────────────────────────────────────────────────
def _read_entry(path: str):
    cached, mime = _cache_get(path)
    if cached:
        return cached, mime
    eid = _entry_id_for_path(path)
    if eid is None:
        return None, None
    try:
        entry = _get_zim()._get_entry_by_id(eid)
        item  = entry.get_item()
        data  = bytes(item.content)
        mime  = str(item.mimetype).split(";")[0].strip()
        _cache_set(path, data, mime)
        return data, mime
    except Exception:
        return None, None

# ── Get article HTML ──────────────────────────────────────────────────────────
def _get_article_html(title: str):
    for path in [title, "A/" + title]:
        data, mime = _read_entry(path)
        if data and "html" in (mime or "").lower():
            return data.decode("utf-8", errors="replace"), path
    return None, None

# ── Resolve img src → ZIM paths ───────────────────────────────────────────────
def _resolve(src: str) -> list[str]:
    if src.startswith(("http://", "https://", "data:")):
        return []
    clean = src.lstrip("./")   # './_assets_/HASH/file' → '_assets_/HASH/file'
    fname = src.split("/")[-1]
    seen, out = set(), []
    for c in [clean, "I/" + fname, "-/" + fname, fname]:
        if c and c not in seen:
            seen.add(c); out.append(c)
    return out

# ── Get best image from an article ───────────────────────────────────────────
def get_article_image(title: str, query_kw: list[str] = None) -> dict | None:
    html, _ = _get_article_html(title)
    if not html:
        return None

    srcs = re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', html, re.IGNORECASE)
    if not srcs:
        return None

    qkw = query_kw or []
    best = None   # (score, size, data, mime, path)

    for src in srcs[:40]:
        fname_lower = src.split("/")[-1].lower()
        if fname_lower.endswith((".svg", ".svg.png")):
            continue
        # Hard skip for UI icons regardless of size
        if any(s in fname_lower for s in ("commons-logo", "wiktionary", "wikisource",
               "symbol_category", "open_access", "favicon", "flag_of")):
            continue
        for zpath in _resolve(src):
            data, mime = _read_entry(zpath)
            if data is None:
                continue
            norm = (mime or "").split(";")[0].strip().lower()
            if not any(t in norm for t in ("jpeg","jpg","png","webp","gif","image")):
                continue
            if len(data) < MIN_BYTES:
                continue
            # Skip downranked images (church interiors, manuscripts, etc.)
            fname_z = zpath.split("/")[-1].lower()
            if any(s in fname_z for s in DOWNRANK_SIGNALS[:8]):  # hard skip for top 8
                continue
            rel = _image_relevance_score(zpath, qkw)
            if best is None or (rel, len(data)) > (best[0], best[1]):
                best = (rel, len(data), data, norm or "image/webp", zpath)
            break

    if best is None:
        return None

    _, _, best_data, best_mime, best_path = best
    b64 = base64.b64encode(best_data).decode()
    return {
        "data_uri": f"data:{best_mime};base64,{b64}",
        "mime":     best_mime,
        "title":    title,
        "src":      best_path,
    }

# ── Query helpers ─────────────────────────────────────────────────────────────
NOISE = {
    "image","images","photo","picture","painting","portrait","drawing",
    "illustration","map","diagram","show","display","get","find","what",
    "does","look","like","tell","me","about","please","describe","list",
    "give","explain","who","was","the","a","an","of","in","on","at","is",
}

def _query_keywords(query: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z0-9]+", query)
            if w.lower() not in NOISE and len(w) > 2]

def _guess_titles(query: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9']+", query)
    clean = [w for w in words if w.lower() not in NOISE]
    if not clean:
        return []
    j = "_".join(clean)
    candidates = [j, "_".join(clean[1:]), "_".join(clean[:3]),
                  "_".join(clean[:4]), "_".join(clean[:5])]
    tc    = ["_".join(w.capitalize() for w in c.split("_")) for c in candidates]
    extra = [j+"_(Leonardo_da_Vinci)", j+"_(painting)", j+"_(artwork)"]
    seen, out = set(), []
    for c in candidates + tc + extra:
        if c and c not in seen:
            seen.add(c); out.append(c)
    return out

# ── Public API ────────────────────────────────────────────────────────────────
def get_images_for_chunks(chunks: list[dict], max_images: int = 2,
                          query: str = "") -> list[dict]:
    images, seen_paths = [], set()
    qkw = _query_keywords(query) if query else []

    def _is_unwanted(zpath: str) -> bool:
        fname = zpath.split("/")[-1].lower()
        return (fname.endswith((".svg", ".svg.png")) or
                any(s in fname for s in DOWNRANK_SIGNALS[:8]))

    def try_asset_path(zpath: str, label: str):
        if len(images) >= max_images or zpath in seen_paths:
            return
        if _is_unwanted(zpath):
            return
        seen_paths.add(zpath)
        data, mime = _read_entry(zpath)
        if data is None or len(data) < MIN_BYTES:
            return
        norm = (mime or "").split(";")[0].strip().lower()
        if not any(t in norm for t in ("jpeg","jpg","png","webp","gif","image")):
            return
        b64 = base64.b64encode(data).decode()
        images.append({
            "data_uri":     f"data:{norm};base64,{b64}",
            "mime":         norm,
            "title":        label,
            "src":          zpath,
            "article_title": label,
        })

    def try_article(title: str):
        if len(images) >= max_images:
            return
        img = get_article_image(title, query_kw=qkw)
        if img and img["src"] not in seen_paths:
            seen_paths.add(img["src"])
            img["article_title"] = title
            images.append(img)

    # ── Pass 1: asset keyword search, scored by relevance ─────────────
    if query and qkw:
        asset_hits = _search_assets_by_keywords(qkw)
        if not asset_hits and len(qkw) > 1:
            asset_hits = _search_assets_by_keywords(qkw[1:])
        if not asset_hits and len(qkw) > 1:
            asset_hits = _search_assets_by_keywords(qkw[:-1])

        # Score + filter candidates, then sort best first
        scored = []
        for zpath in asset_hits[:30]:
            if _is_unwanted(zpath):
                continue
            data, mime = _read_entry(zpath)
            if data and len(data) >= MIN_BYTES:
                rel = _image_relevance_score(zpath, qkw)
                scored.append((rel, len(data), zpath))
        scored.sort(reverse=True)

        for _, _, zpath in scored[:max_images]:
            try_asset_path(zpath, query)

    # ── Pass 2: guess article title from query ─────────────────────────
    if len(images) < max_images and query:
        for t in _guess_titles(query):
            try_article(t)
            if len(images) >= max_images:
                return images

    # ── Pass 3: chunk article titles ──────────────────────────────────
    seen_titles: set[str] = set()
    for chunk in chunks:
        if len(images) >= max_images:
            break
        title = chunk.get("title", "")
        norm  = title.lower().replace("_", " ").strip()
        if norm in seen_titles:
            continue
        seen_titles.add(norm)
        try_article(title)

    return images


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    title = sys.argv[1] if len(sys.argv) > 1 else "Last_Supper_(Leonardo_da_Vinci)"
    query = sys.argv[2] if len(sys.argv) > 2 else title.replace("_", " ")
    print(f"Testing: title='{title}'  query='{query}'")
    img = get_article_image(title, query_kw=_query_keywords(query))
    if img:
        print(f"  [OK] src={img['src']}  mime={img['mime']}  "
              f"size={len(img['data_uri'])} chars")
    else:
        print("  [miss] No image found.")
