# YouTube Video Summarizer & Q&A (RAG Bot)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3.x-1C3C3C)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-00599C)
![IBM watsonx.ai](https://img.shields.io/badge/LLM-IBM%20watsonx.ai-052FAD)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)

A **Retrieval-Augmented Generation (RAG)** application that extracts transcripts from YouTube videos, indexes them with **FAISS** vector similarity search, and answers questions or generates concise summaries using **IBM watsonx.ai** foundation models through a **Gradio** web interface.

> Built as part of the **IBM RAG and Agentic AI** course on Coursera and refactored to run cleanly on a local machine outside the Skills Network IDE.

---

## Demo

![YouTube Video Summarizer and Q&A Interface](Ytbot.png)

*Screenshot captured from the initial working version running inside the Coursera Skills Network lab environment.*

---

## Features

- **Flexible YouTube URL Parsing** — Supports standard `youtube.com/watch?v=...`, `youtu.be/...`, `youtube.com/shorts/...`, and `youtube.com/embed/...` links.
- **Smart Transcript Extraction** — Fetches English transcripts via `youtube-transcript-api`, prioritizing manually created captions over auto-generated ones.
- **Video Summarization** — Generates a concise summary of the spoken transcript while ignoring timestamps.
- **RAG-Based Question Answering** — Splits transcripts into overlapping chunks, embeds them with IBM Granite embeddings, stores them in a FAISS index, retrieves the top-$k$ relevant chunks (`k=7`), and generates grounded answers.
- **Transcript Caching & Live Status** — Tracks the active video URL so follow-up questions reuse the cached transcript, while switching to a new URL automatically refreshes it and updates the **Transcript Status** box.
- **Local-First Configuration** — Loads credentials and model IDs from a `.env` file with clear validation errors instead of relying on hardcoded lab settings.

---

## RAG Architecture

```mermaid
flowchart LR
    U["YouTube URL"] --> ID["Extract Video ID"]
    ID --> T["Fetch English Transcript (youtube-transcript-api)"]
    T --> P["Preprocess Transcript (Text + Timestamp)"]

    P --> SUM["Summary Prompt + LLMChain"]
    SUM --> LLM1["IBM watsonx.ai LLM (ibm/granite-4-h-small)"]
    LLM1 --> OUT1["Video Summary"]

    P --> C["Chunk Text (RecursiveCharacterTextSplitter)"]
    C --> E["Embeddings (ibm/granite-embedding-278m-multilingual)"]
    E --> DB["FAISS Vector Store"]
    Q["User Question"] --> RET["Similarity Search (top k=7)"]
    DB --> RET
    RET --> QA["QA Prompt + LLMChain"]
    QA --> LLM2["IBM watsonx.ai LLM"]
    LLM2 --> OUT2["Grounded Answer"]
```

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **Language** | Python 3.10+ |
| **Orchestration** | LangChain (`0.3.x`) — `RecursiveCharacterTextSplitter`, `PromptTemplate`, `LLMChain` |
| **LLM** | IBM watsonx.ai (`ibm/granite-4-h-small`, configurable) |
| **Embeddings** | IBM watsonx.ai (`ibm/granite-embedding-278m-multilingual`, configurable) |
| **Vector Database** | FAISS (`faiss-cpu`) |
| **Transcript Loader** | `youtube-transcript-api` (`1.x`) |
| **Web Interface** | Gradio |
| **Config Management** | `python-dotenv` |

---

## Project Structure

```text
ytbot/
├── ytbot.py            # Main RAG pipeline and Gradio web application
├── requirements.txt    # Compatible Python dependencies (pinned major/minor ranges)
├── .env.example        # Template for IBM watsonx.ai credentials and model config
├── .gitignore          # Excludes secrets, venvs, caches, and generated files
├── Ytbot.png           # Application UI screenshot
├── README.md           # Project documentation and setup guide
└── IMPROVEMENTS.md     # Recommended enhancements & Agentic RAG roadmap
```

---

## Getting Started (Local Setup)

### 1. Prerequisites

- **Python 3.10+** installed on your machine
- An **IBM Cloud** account with access to **IBM watsonx.ai**:
  1. **API Key:** Create one at [IBM Cloud API Keys](https://cloud.ibm.com/iam/apikeys).
  2. **Project ID:** Open your watsonx.ai project, then go to **Manage → General → Project ID**.
  3. **Service URL:** Match the region where your watsonx.ai service is provisioned (default: `https://us-south.ml.cloud.ibm.com`).

> Don't have an IBM watsonx.ai account? See [IMPROVEMENTS.md](IMPROVEMENTS.md) for how to swap in local open-source models (e.g., Ollama + HuggingFace embeddings).

### 2. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 3. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Then edit `.env`:

```env
WATSONX_APIKEY=your_ibm_cloud_api_key_here
WATSONX_PROJECT_ID=your_watsonx_project_id_here
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_LLM_MODEL_ID=ibm/granite-4-h-small
WATSONX_EMBEDDING_MODEL_ID=ibm/granite-embedding-278m-multilingual
```

> **Security Note:** `.env` is listed in `.gitignore`. Never commit your real API key or project ID to GitHub.

### 6. Run the Application

```bash
python ytbot.py
```

Open your browser and go to:

```text
http://127.0.0.1:7860
```

---

## Configuration Reference

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `WATSONX_APIKEY` | Yes | — | Your IBM Cloud API key |
| `WATSONX_PROJECT_ID` | Yes | — | Your IBM watsonx.ai project ID |
| `WATSONX_URL` | No | `https://us-south.ml.cloud.ibm.com` | Regional watsonx.ai endpoint URL (`eu-de`, `eu-gb`, `jp-tok`, etc.) |
| `WATSONX_LLM_MODEL_ID` | No | `ibm/granite-4-h-small` | Foundation model used for summarization and Q&A |
| `WATSONX_EMBEDDING_MODEL_ID` | No | `ibm/granite-embedding-278m-multilingual` | Embedding model used to build the FAISS index |

---

## Usage

1. Paste a YouTube video URL into **YouTube Video URL**.
2. Click **Summarize Video** to fetch the transcript and generate a summary.
3. Enter a specific question in **Ask a Question About the Video** and click **Ask a Question**.
4. Check **Transcript Status** to see whether the transcript was freshly fetched, reused from cache, or unavailable.

---

## What Changed from the Coursera Skills Network IDE

| Area | Skills Network Lab | Local Version |
| --- | --- | --- |
| **Authentication** | Auto-injected; no API key required | Loaded from `.env` via `python-dotenv` with validation |
| **Project ID** | Hardcoded `"skills-network"` | Configurable via `WATSONX_PROJECT_ID` |
| **Server Binding** | `server_name="0.0.0.0"` | `server_name="127.0.0.1"` inside `if __name__ == "__main__":` |
| **URL & Transcript Handling** | Single regex; unhandled `None` transcript | Supports `watch`, `youtu.be`, `shorts`, `embed`; graceful errors |
| **Transcript State** | Stale transcript could persist across URLs | Tracks `current_video_url` and updates **Transcript Status** |
| **Code Cleanup** | Unused imports & lab HTML docstring tags | Cleaned imports, docstrings, and accurate comments |

---

## Troubleshooting

- **`Missing required IBM watsonx.ai environment variable(s)`**
  Make sure `.env` exists in the project root and contains valid values for `WATSONX_APIKEY` and `WATSONX_PROJECT_ID`.
- **`No English transcript found (or transcripts are disabled)`**
  The video may have captions disabled or only provide non-English transcripts. Try another video with English captions enabled.
- **`Invalid YouTube URL`**
  Ensure the link is a valid `youtube.com/watch?v=...`, `youtu.be/...`, `shorts/...`, or `embed/...` URL.
- **Slow responses on repeated questions**
  The current learning implementation rebuilds the in-memory FAISS index on each question. Caching the index per video is listed as a top enhancement in [IMPROVEMENTS.md](IMPROVEMENTS.md).
- **Port `7860` already in use**
  Close the existing process or change `server_port=7860` in `ytbot.py`. If running inside Docker or a remote lab, switch `server_name` back to `"0.0.0.0"`.

---

## Future Improvements

See [IMPROVEMENTS.md](IMPROVEMENTS.md) for prioritized technical upgrades, including FAISS index caching, migrating from `LLMChain` to LCEL, prompt-template alignment, local/open-source model support (Ollama + HuggingFace), timestamped citations, and evolving this into an **Agentic RAG** workflow.

---

## Acknowledgements

- Original lab concept from the **IBM RAG and Agentic AI** course on Coursera.
- Built with [LangChain](https://www.langchain.com/), [FAISS](https://github.com/facebookresearch/faiss), [IBM watsonx.ai](https://www.ibm.com/products/watsonx-ai), [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api), and [Gradio](https://www.gradio.app/).
