"""FastAPI backend for the Operator chatbot UI (agentic version)."""
from __future__ import annotations

import os
import sys
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from grid_coordinator.audit import reset_log
from grid_coordinator.agents.operator_chat import operator_message
from grid_coordinator.controller import GridCoordinatorController
from grid_coordinator.rag.indexer import Indexer
from grid_coordinator.rag.retriever import Retriever
from grid_coordinator.rag.store import VectorStore
from grid_coordinator.simulator import Simulator


def _build_controller() -> GridCoordinatorController:
    store = VectorStore()
    indexer = Indexer(store)
    indexer.load_runbooks("data/runbooks")
    indexer.load_physics_notes("data/physics_notes")
    indexer.load_seed_incidents("data/seed_incidents.jsonl")
    store.build()
    retriever = Retriever(store)
    sim = Simulator(substations=[f"S{i+1:02d}" for i in range(20)], seed=42)
    # No pre-warm by default; calm at startup
    return GridCoordinatorController(sim, retriever)


reset_log()
CONTROLLER = _build_controller()
RECENT: List[dict] = []

app = FastAPI(title="Grid Coordinator API")
app.add_middleware(CORSMiddleware,
                   allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/telemetry")
def telemetry() -> dict:
    t = CONTROLLER.sim.get_telemetry()
    return {s: {"load_mw": v.load_mw, "trigger_mw": v.active_trigger_mw,
                "voltage_pu": v.voltage_pu, "frequency_hz": v.frequency_hz,
                "spillover_mw": v.neighbour_spillover}
            for s, v in t.items()}


@app.post("/tick")
def tick() -> dict:
    summary = CONTROLLER.run_tick()
    RECENT.append(summary)
    if len(RECENT) > 100:
        RECENT.pop(0)
    return summary


@app.get("/history")
def history(n: int = 20) -> List[dict]:
    return RECENT[-n:]


@app.post("/chat")
def chat_endpoint(req: ChatRequest) -> dict:
    from grid_coordinator.simulator import SCENARIOS
    ctx = {"sim": CONTROLLER.sim, "recent": RECENT, "controller": CONTROLLER, "scenarios_available": SCENARIOS}
    result = operator_message(req.message, ctx)
    return {
        "reply": result.reply,
        "artifacts": result.artifacts,
        "tool_calls": result.tool_calls,
    }


# Static UI
UI_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "ui")
if os.path.isdir(UI_DIR):
    app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

    @app.get("/")
    def root() -> FileResponse:
        return FileResponse(os.path.join(UI_DIR, "index.html"))
