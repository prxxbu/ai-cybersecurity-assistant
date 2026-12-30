"""FastAPI service and a static, same-origin browser interface."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.ollama import ModelUnavailable, OllamaClient, OllamaEmbedder, OllamaGenerator
from app.retrieval import HashEmbedder, Retriever, load_passages
from app.service import Assistant, ChatRequest, ChatResponse

ROOT = Path(__file__).resolve().parents[1]


def local_ollama_url() -> str:
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
    parts = urlparse(url)
    if (parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parts.username or parts.password or parts.query or parts.fragment or parts.path not in {"", "/"}):
        raise ValueError("OLLAMA_URL must be a local HTTP origin")
    return url


def create_app(assistant: Assistant | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        client = None
        try:
            if assistant is not None:
                api.state.assistant = assistant
            else:
                mode = os.getenv("APP_MODE", "demo").lower()
                passages = load_passages(ROOT / "knowledge" / "security_guides.json")
                if mode == "demo":
                    api.state.assistant = Assistant(Retriever(passages, HashEmbedder(), 0.18))
                elif mode == "rag":
                    client = httpx.Client(timeout=120, trust_env=False)
                    service = OllamaClient(local_ollama_url(), client)
                    embeddings = OllamaEmbedder(service, os.getenv("EMBED_MODEL", "nomic-embed-text"))
                    generator = OllamaGenerator(service, os.getenv("CHAT_MODEL", "llama3.2:3b"))
                    threshold = float(os.getenv("MIN_SIMILARITY", "0.35"))
                    if not 0 <= threshold <= 1:
                        raise ValueError("MIN_SIMILARITY must be between zero and one")
                    api.state.assistant = Assistant(Retriever(passages, embeddings, threshold), generator)
                else:
                    raise ValueError("APP_MODE must be demo or rag")
            yield
        finally:
            if client is not None:
                client.close()

    api = FastAPI(title="Cybersecurity Knowledge Assistant", version="1.0.0", lifespan=lifespan)
    api.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")

    @api.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "web" / "index.html")

    @api.get("/health")
    def health(request: Request):
        service = request.app.state.assistant
        return {"status": "ok", "mode": "rag" if service.generator else "demo",
                "embedding_model": service.retriever.embedder.name,
                "indexed_passages": service.retriever.index.ntotal}

    @api.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request):
        try:
            return request.app.state.assistant.respond(payload)
        except (ModelUnavailable, ValueError):
            raise HTTPException(status_code=503, detail="Retrieval is unavailable. Check your local model configuration.") from None

    return api


app = create_app()
