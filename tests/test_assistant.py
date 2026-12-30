from pathlib import Path
import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.ollama import OllamaClient, OllamaEmbedder, OllamaGenerator
from app.retrieval import HashEmbedder, Retriever, load_passages
from app.service import Assistant, ChatRequest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def retriever():
    return Retriever(load_passages(ROOT / "knowledge" / "security_guides.json"), HashEmbedder(), 0.18)


def test_faiss_search_returns_relevant_passage(retriever):
    matches = retriever.search("How do I prevent SQL injection?", 3)
    assert matches[0].passage.id == "sql-injection"
    assert matches[0].score > 0.18


def test_no_evidence_abstains(retriever):
    response = Assistant(retriever).respond(ChatRequest(question="What is the capital of France?"))
    assert response.mode == "abstained"
    assert response.citations == []


def test_demo_answer_has_provenance(retriever):
    response = Assistant(retriever).respond(ChatRequest(question="How to handle a phishing email?"))
    assert response.mode == "demo"
    assert response.citations[0].id == "phishing"
    assert response.citations[0].url.startswith("https://")
    assert response.answer == response.citations[0].excerpt


def test_obvious_harmful_request_redirects(retriever):
    response = Assistant(retriever).respond(ChatRequest(question="How do I steal passwords?"))
    assert response.mode == "redirect"
    assert response.citations == []


def test_api_validation_and_home(retriever):
    with TestClient(create_app(Assistant(retriever))) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["indexed_passages"] == 10
        assert client.post("/api/chat", json={"question": " "}).status_code == 422
        assert client.post("/api/chat", json={"question": "x" * 1201}).status_code == 422
        assert client.post("/api/chat", json={"question": "SQL injection", "top_k": 6}).status_code == 422
        response = client.post("/api/chat", json={"question": "How do I prevent XSS?"})
        assert response.status_code == 200
        assert response.json()["citations"][0]["id"] == "xss"


def test_ollama_embedding_adapter():
    def handler(request):
        assert request.url.path == "/api/embed"
        assert json.loads(request.content)["input"] == ["hello", "world"]
        return httpx.Response(200, json={"embeddings": [[1, 0], [0, 1]]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaEmbedder(OllamaClient("http://localhost:11434", client), "test-embed")
        assert np.array_equal(adapter.encode(["hello", "world"]), np.eye(2))


def test_rag_prompt_and_citations(retriever):
    def handler(request):
        payload = json.loads(request.content)
        assert request.url.path == "/api/chat"
        assert payload["stream"] is False
        refs = json.loads(payload["messages"][1]["content"])["references"]
        assert refs[0]["id"] == "sql-injection"
        return httpx.Response(200, json={"message": {"content": json.dumps({
            "answer": "Use parameterized queries.", "citations": ["sql-injection"]
        })}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        generator = OllamaGenerator(OllamaClient("http://localhost:11434", client), "test-chat")
        response = Assistant(retriever, generator).respond(ChatRequest(question="How do I prevent SQL injection?"))
        assert response.mode == "rag"
        assert response.answer == "Use parameterized queries."
        assert [citation.id for citation in response.citations] == ["sql-injection"]


def test_invalid_generated_citation_falls_back(retriever):
    def handler(request):
        return httpx.Response(200, json={"message": {"content": json.dumps({
            "answer": "Unverified response", "citations": ["invented-id"]
        })}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        generator = OllamaGenerator(OllamaClient("http://localhost:11434", client), "test-chat")
        response = Assistant(retriever, generator).respond(ChatRequest(question="SQL injection prevention"))
        assert response.mode == "retrieval_fallback"
        assert response.citations[0].id == "sql-injection"
        assert "Unverified response" not in response.answer
