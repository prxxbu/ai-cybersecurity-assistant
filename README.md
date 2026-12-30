# AI Cybersecurity Assistant

A retrieval-augmented cybersecurity chatbot that uses **Python, FastAPI, FAISS, local LLMs and vector embeddings** to deliver defensive security guidance with references. Includes a browser chat interface, an offline demo, automated tests, and a small reproducible retrieval evaluation.

## Demo

See [an actual demo API response](docs/sample_response.json), including the source excerpt and similarity score. Run the app locally to open the browser-based chat interface.

## What it does

- Answers questions about secure coding, password storage, phishing awareness, secrets management, access control, patching and ransomware response.
- Searches a corpus of ten original, curated defensive guidance passages based on OWASP and CISA references.
- Builds an in-memory FAISS vector index and retrieves relevant passages using cosine similarity.
- In full RAG mode, passes retrieved evidence to a local Ollama language model and returns an answer with validated source IDs.
- Abstains when the retrieval threshold is not met and falls back to a retrieved excerpt when generation fails or citations are invalid.
- Provides a REST API, interactive OpenAPI documentation and an accessible browser chat interface.

## Architecture

```mermaid
flowchart TD
    KB["Curated OWASP / CISA guidance"] --> EMB["Embedding model"]
    EMB --> IDX["FAISS IndexFlatIP"]
    U["User question"] --> API["FastAPI /api/chat"]
    API --> CHECK["Defensive intent check"]
    CHECK --> Q["Query embeddings"]
    Q --> IDX
    IDX --> RET["Top-k source passages"]
    RET --> GATE{"Relevant evidence?"}
    GATE -- No --> ABS["Abstain"]
    GATE -- Yes --> MODE{"App mode"}
    MODE -- RAG --> LLM["Ollama local LLM"]
    MODE -- Demo --> EX["Retrieved excerpt"]
    LLM --> VALID["Validate citation IDs"]
    VALID --> R["Answer + source references"]
    EX --> R
    ABS --> R
```

**Why RAG?** Instead of relying exclusively on a model's learned knowledge, the assistant retrieves relevant reference excerpts and includes them in its generation prompt. The application verifies that cited IDs came from the retrieved set; it does not independently verify every generated claim.

## Quick start — no model download or API key

Prerequisites: Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate             # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in a browser. Swagger UI: **http://127.0.0.1:8000/docs**.

This defaults to **retrieval-only demo mode**, using deterministic hashed lexical vectors and real FAISS similarity search. It returns the top relevant passage rather than pretending to call an LLM. No credentials or setup of a model server are required.

## Full RAG mode — local LLM and dense embeddings

Install [Ollama](https://ollama.com/) from its official distribution and start the Ollama service. In a terminal:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

These models require local disk space and memory. If Ollama is not already running, start it using its official app or `ollama serve`.

With the Python virtual environment activated:

```bash
APP_MODE=rag EMBED_MODEL=nomic-embed-text CHAT_MODEL=llama3.2:3b \
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell, set `$env:APP_MODE = "rag"` and run the same Uvicorn command. The default model names are already set.

The service embeds the knowledge passages at startup with Ollama's embedding API. For each question it embeds the question, searches FAISS, and submits the best passages to the chat model. Both endpoints run against the local Ollama server; no hosted LLM API or LangChain dependency is required.

| Environment variable | Default | Purpose |
|---|---|---|
| APP_MODE | demo | Choose demo or rag |
| OLLAMA_URL | http://127.0.0.1:11434 | Loopback Ollama service |
| EMBED_MODEL | nomic-embed-text | Dense embedding model in rag mode |
| CHAT_MODEL | llama3.2:3b | Chat LLM in rag mode |
| MIN_SIMILARITY | 0.35 | RAG-mode similarity threshold (calibrate for the selected model) |

The demo has a separate lexical threshold of 0.18. Similarity scores are **not confidence probabilities**.

## REST API

| Method | Path | Description |
|---|---|---|
| GET | / | Chat interface |
| GET | /health | Service mode and index size |
| POST | /api/chat | Answer a question |
| GET | /docs | Interactive OpenAPI docs |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"How can I prevent SQL injection?","top_k":3}'
```

A response has the following fields:

- `answer`: generated answer or retrieved excerpt
- `mode`: `rag`, `demo`, `retrieval_fallback`, `abstained` or `redirect`
- `citations`: retrieved source IDs, titles, reference URLs, excerpts and similarity scores
- `note`: context about a demo or fallback response, when applicable

Each question is independent; the browser displays chat history but the API is stateless. It does not store conversation transcripts.

## Evaluation and testing

```bash
python -m pytest -q
python scripts/evaluate_retrieval.py
```

The automated suite covers relevant retrieval, abstention, source provenance, input validation, obvious harmful-intent redirection, the Ollama embedding API adapter, grounded prompt and citation construction, and invalid-citation fallback. HTTP model calls in tests are mocked; actual FAISS indexing and FastAPI requests execute locally.

The included **ten hand-authored evaluation questions** target the ten curated references. The local lexical demo achieved **10/10 top-1** and **10/10 hit@3** on these examples. This small in-domain check is for regression testing, not a measure of generalization or LLM answer quality. A live Ollama model was not available in the development environment, so live dense embedding and LLM generation have not been independently validated here.

GitHub Actions runs the tests and demo evaluation on pushes and pull requests.

## Repository structure

```text
ai-cybersecurity-assistant/
├── app/
│   ├── main.py                  # FastAPI application and initialization
│   ├── retrieval.py             # FAISS index and vector retrieval
│   ├── ollama.py                # Local embedding/chat API adapter
│   └── service.py               # RAG orchestration, validation, citation output
├── knowledge/
│   └── security_guides.json     # Ten curated reference passages
├── web/
│   ├── index.html
│   ├── style.css
│   └── app.js                   # Lightweight browser UI
├── tests/test_assistant.py
├── scripts/evaluate_retrieval.py
├── docs/sample_response.json
├── .github/workflows/ci.yml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Security and limitations

This is a local educational prototype focused on defensive cybersecurity. It does not scan systems, execute shell commands, access live company data or take security actions. The input intent filter is a limited heuristic, not a comprehensive misuse detector. Retrieved references are curated and treated as data; the system restricts citations but cannot guarantee model output accuracy or resistance to prompt injection. Always verify critical decisions with a qualified security team.

The default server binds to the loopback interface. Do not expose this prototype publicly without production controls such as authentication, rate limiting, TLS, monitoring, vetted content, and robust safety evaluations. Avoid entering actual passwords, personal information, access tokens or confidential incident data. All sample passages are original short summaries, not copied source documents.

## References

- [OWASP Cheat Sheet Series](https://cheatsheetseries.owasp.org/) — individual reference links are embedded in the knowledge base.
- [CISA Secure Our World](https://www.cisa.gov/secure-our-world)
- [FAISS similarity measures](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
- [Ollama embedding API](https://docs.ollama.com/api/embed)
- [Ollama chat API](https://docs.ollama.com/api/chat)
- [FastAPI documentation](https://fastapi.tiangolo.com/)

### Export retrieval metrics

Run `python scripts/evaluate_retrieval.py --json` for a machine-readable report
containing top-1 hits, hit@3, mean reciprocal rank (MRR), and abstentions.
MRR assigns a score of one divided by the target's rank, or zero if the
target was not found. These metrics evaluate only retrieval on the tiny
curated query set, not generated answer quality. The script returns a
nonzero exit code if fewer than nine queries retrieve the expected
reference in the top three.
