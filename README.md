# 📜 Wikipedia History RAG Agent

A fully **offline** question-answering app for history. Ask a question, and it
searches \~6.7 million text chunks from an offline Wikipedia history archive,
then answers with a local LLM, showing its sources and matching images.

> Built as a learning project. No cloud APIs, no API keys, everything runs on your own PC.

## ✨ Features

* **Semantic search** over 6.7M chunks (FAISS + `all-MiniLM-L6-v2` embeddings)
* **Smart re-ranking**: keyword and article-title boosts, de-duplication, penalties for useless sections ("Further reading", "See also"...)
* **Typo tolerance** ("Secod world war" → "Second world war") and aliases (WW2 → World War II)
* **Off-topic guard**: questions unrelated to history are politely refused instead of answered from nowhere
* **Local LLM** answers via [Ollama](https://ollama.com) (`llama3.2`), streamed token by token, with inline `\\\[1]` citations
* **Images** pulled straight from the offline ZIM file
* **Streamlit UI** with source cards, relevance scores, article-title autocomplete, and LAN access

## 🧠 How it works

```
Question
   │  typo fix + aliases (WW2 → World War II)
   ▼
Embed query (all-MiniLM-L6-v2) ──► FAISS top-100 chunks
   │                                  + exact-title article injection
   ▼
De-duplicate ► keyword / title re-rank ► relevance gates
   │
   ▼
Top-5 chunks ──► prompt ──► Ollama (llama3.2) ──► streamed answer + sources + images
```

|File|Role|
|-|-|
|`app.py`|Streamlit chat interface|
|`rag\\\_engine.py`|Retrieval (FAISS + re-ranking + gates) and answer generation|
|`image\\\_fetcher.py`|Extracts relevant images from the ZIM file|
|`build\_database.py.py`|One-time: reads the ZIM, chunks articles, embeds them, builds the FAISS index|
|`build\\\_bm25.py`|One-time: builds the metadata/keyword index used for title autocomplete|

## 🧰 Requirements

* Windows/Linux/macOS, **Python 3.10+**
* \~16 GB RAM recommended (the FAISS index is \~9 GB), \~25 GB free disk for generated files
* An NVIDIA GPU makes building the index much faster (optional)
* [Ollama](https://ollama.com/download) installed
* A Wikipedia history ZIM file from [library.kiwix.org](https://library.kiwix.org) (e.g. `wikipedia\\\_en\\\_history\\\_maxi\\\_\\\*.zim`)

## 🚀 Setup

**1. Clone and install**

```bash
git clone https://github.com/kotitvv/Wikipedia\_History\_RAG.git
cd Wikipedia\_History\_RAG
python -m venv .venv
.venv\\\\Scripts\\\\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Download the model for answers**

```bash
ollama pull llama3.2
```

**3. Set your paths**  ⚠️ important
The scripts currently contain Windows paths at the top of each file. Edit them to match your machine:

* `ZIM\\\_PATH`: where you saved the `.zim` file (in `build\_database.py.py` and `image\\\_fetcher.py`)
* `PROJECT\\\_DIR`: the folder where the generated index files will be stored (in `build\_database.py.py`, `build\\\_bm25.py`, `rag\\\_engine.py`, `app.py`, `image\\\_fetcher.py`)

**4. Build the indexes (one time, takes hours for the full archive)**

```bash
python build\_database.py.py     # builds faiss\\\_index.bin + faiss\\\_meta.pkl (resumes if interrupted)
python build\\\_bm25.py            # builds bm25\\\_meta.pkl (used for title autocomplete)
```

These generated files are large and are **not** stored in this repository.

**5. Run the app**

```bash
ollama serve                    # if Ollama isn't already running
streamlit run app.py
```

Open http://localhost:8501. To let other devices on your network connect:

```bash
streamlit run app.py --server.address=0.0.0.0 --server.port=8501
```

## ⚙️ Tuning (in `rag\\\_engine.py`)

|Setting|Meaning|
|-|-|
|`MIN\\\_SEMANTIC\\\_SCORE` (0.30)|Below this the search treats the query as off-topic|
|`STRONG\\\_SCORE` (0.55)|Above this the match is trusted without the title check|
|`FAISS\\\_TOP\\\_K` (100) / `RERANK\\\_TOP\\\_K` (5)|Candidates retrieved / chunks given to the LLM|
|`OLLAMA\\\_MODEL`|Any model you have pulled in Ollama|

Run `python rag\\\_engine.py "your question"` to see the scores and sources in the terminal.

## 🩹 Troubleshooting

* **"Ollama is not running"**: start it with `ollama serve`.
* **First search is slow**: the app loads a 9 GB index and builds a title index once; later searches are fast.
* **Good questions get "couldn't find relevant information"**: lower `MIN\\\_SEMANTIC\\\_SCORE` / `STRONG\\\_SCORE` a little.
* **Wrong or missing images**: delete `path\\\_index\\\_cache.pkl` and `image\\\_cache/` and run again.
* **Changed the ZIM file?** Delete `path\\\_index\\\_cache.pkl` and `title\\\_index\\\_cache.pkl`, and rebuild the FAISS index.

## 🗺️ Ideas to extend

Hybrid BM25 + vector search, a cross-encoder re-ranker, a LoRA-fine-tuned answer model, conversation memory, multilingual support.

## 📄 License \& credits

Code: [MIT License](LICENSE).
Wikipedia text and images are © their contributors, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This repo does
**not** include Wikipedia data; you download it yourself from Kiwix.
Built with [FAISS](https://github.com/facebookresearch/faiss), [Sentence-Transformers](https://www.sbert.net),
[Streamlit](https://streamlit.io), [Ollama](https://ollama.com) and [libzim](https://github.com/openzim/python-libzim).

