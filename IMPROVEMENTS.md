# Suggested Improvements & Roadmap

This document captures concrete, prioritized improvements for [ytbot.py](ytbot.py) to take the project from a course learning prototype to a production-quality **RAG & Agentic AI** portfolio application.

---

## 1. High-Impact Quick Wins (Performance & Reliability)

- **Cache the FAISS index and model instances per video**
  Currently, `answer_question()` re-chunks the transcript, re-embeds every chunk via the watsonx.ai API, rebuilds the FAISS index, and re-instantiates `WatsonxLLM` on *every* question. Caching the FAISS index (in memory keyed by `video_id`, or persisted locally via `faiss_index.save_local()`) dramatically reduces latency and API costs.
- **Move shared state from globals to `gr.State`**
  Module-level globals (`fetched_transcript`, `processed_transcript`, `current_video_url`) are shared across sessions. Moving them into Gradio's `gr.State` makes the app safe for concurrent users.
- **Format retrieved documents before passing them to the LLM**
  `generate_answer()` currently passes raw `Document` objects directly to `qa_chain.predict(context=relevant_context, ...)`, so the prompt receives Python `repr()` strings (`[Document(page_content=...)]`). Joining clean text (`"\n\n".join(doc.page_content for doc in docs)`) reduces token waste and improves answer quality.
- **Tune chunk size and separate metadata from spoken text**
  The current `chunk_size=200, chunk_overlap=20` is very small for spoken transcripts and can split sentences mid-thought. Try `chunk_size=800–1000` with `chunk_overlap=100–150`, and store timestamps in LangChain `Document.metadata` instead of embedding `"Text: ... Start: ..."` inside every chunk.
- **Handle long transcripts during summarization**
  `summarize_video()` currently sends the full transcript in a single prompt call, which can exceed context limits on long videos (e.g., 1+ hour lectures). Implement a **map-reduce** or **refine** summarization chain for transcripts above a token threshold.
- **Align prompt templates with the active model**
  Both prompt templates currently contain Llama-3 special tokens (`<|begin_of_text|>`, `<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>`) carried over from the course template while defaulting to `ibm/granite-4-h-small`. Replacing them with model-agnostic prompts (or `ChatPromptTemplate`) avoids prompt-format mismatches when switching models.

---

## 2. Modernize the LangChain Stack

- **Migrate from `LLMChain` to LCEL**
  `LLMChain` is deprecated in LangChain `0.3.x` and removed in `1.x`. Replacing it with LangChain Expression Language (`prompt | llm | StrOutputParser()`) and modern imports (`langchain_core`, `langchain_text_splitters`) keeps the codebase compatible with future LangChain releases.
- **Pin exact tested versions for reproducible builds**
  When deploying (e.g., Hugging Face Spaces or Docker), generate a lockfile (`pip freeze` or `uv.lock`) so deployments remain identical across environments.

---

## 3. RAG Quality & User Experience

- **Add clickable timestamped citations**
  Store each chunk's `start` time in metadata and show source snippets linked directly to `https://www.youtube.com/watch?v=<video_id>&t=<seconds>s` so users can verify answers against the video.
- **Add hallucination guardrails**
  Update the QA prompt to explicitly respond *"I couldn't find this information in the video transcript."* when retrieved context does not support an answer, and optionally expose similarity scores.
- **Upgrade retrieval with hybrid search or reranking**
  Pair FAISS dense similarity search with BM25 lexical search (e.g., `EnsembleRetriever`) or a cross-encoder reranker to improve accuracy on exact names, acronyms, numbers, and technical terms.
- **Support multiple transcript languages**
  Replace the hardcoded `'en'` language filter with a dropdown of available transcript languages (plus optional fallback to auto-translated captions).
- **Add a local, zero-cost LLM option (Ollama + HuggingFace)**
  Introduce a provider toggle (e.g., `LLM_PROVIDER=watsonx|ollama`) with local `sentence-transformers` embeddings so anyone can try the app locally without an IBM Cloud account.
- **Upgrade the UI (Chat mode or optional Streamlit app)**
  - In Gradio: switch to `gr.ChatInterface` with conversation history for natural follow-up questions.
  - Alternative frontend: add a **Streamlit** interface (`app_streamlit.py`) if you want to showcase both frameworks.

---

## 4. Evolve Toward Agentic AI

- **Build an Agentic RAG workflow with LangGraph**
  Convert the fixed linear flow into a stateful graph that can:
  1. Route high-level requests (*"summarize the main points"*) vs. specific fact lookups.
  2. Grade retrieved chunks for relevance and rewrite/expand the query if retrieval confidence is low.
  3. Ask clarifying questions or clearly indicate when the answer is not in the video.
- **Expose video analysis as callable tools**
  Wrap `fetch_transcript`, `search_transcript`, `get_segment_by_timestamp`, and `summarize_topics` as LangChain tools so an agent can handle multi-step tasks (e.g., comparing two YouTube videos side by side).

---

## 5. Engineering & Portfolio Polish

- **Split `ytbot.py` into clean modules**
  ```text
  src/
  ├── config.py          # Env loading & validation
  ├── transcript.py      # URL parsing & transcript fetching/preprocessing
  ├── rag_pipeline.py    # Chunking, embeddings, FAISS caching, chains
  └── app.py             # Gradio UI
  ```
- **Add unit tests (`pytest`)**
  Cover `get_video_id()`, `process()`, chunking, URL switching, and missing-credential validation with mocked transcript/LLM calls.
- **Add RAG evaluation metrics**
  Evaluate retrieval relevance, faithfulness, and answer correctness on a small curated set of videos using frameworks like **Ragas** or **DeepEval**.
- **Refresh the demo screenshot**
  Replace `Ytbot.png` with a screenshot captured from `http://127.0.0.1:7860` so it showcases the updated local app (with **Transcript Status** populated) rather than the temporary Coursera lab URL.
- **Add a `LICENSE` file**
  Include an MIT license if you want others to freely reuse and learn from the repository.
