"""Smoke tests for the operator chatbot tool-calling loop."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

os.environ["LLM_BACKEND"] = "mock"

from fastapi.testclient import TestClient
from api.server import app


def _warmup(client):
    for _ in range(5):
        client.post("/tick")


def test_chat_plot_returns_image_artifact():
    client = TestClient(app)
    _warmup(client)
    r = client.post("/chat", json={"message": "plot the load on A, B, C"}).json()
    assert r["tool_calls"][0]["tool"] == "plot_loads"
    assert any(a["type"] == "image" for a in r["artifacts"])


def test_chat_telemetry_returns_real_numbers():
    client = TestClient(app)
    _warmup(client)
    r = client.post("/chat", json={"message": "what is the current telemetry?"}).json()
    assert r["tool_calls"][0]["tool"] == "get_telemetry"
    assert "MW" in r["reply"]


def test_chat_history_returns_history():
    client = TestClient(app)
    _warmup(client)
    r = client.post("/chat", json={"message": "show me the last 5 decisions"}).json()
    assert r["tool_calls"][0]["tool"] == "get_history"


def test_chat_explain_returns_trace():
    client = TestClient(app)
    _warmup(client)
    r = client.post("/chat", json={"message": "why did you choose that plan?"}).json()
    assert r["tool_calls"][0]["tool"] == "explain_tick"
