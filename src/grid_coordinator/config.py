"""Frozen config object, loaded from environment with defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _envi(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _envf(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


@dataclass(frozen=True)
class Config:
    ollama_base_url: str = _env("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = _env("OLLAMA_MODEL", "qwen2.5:3b")
    llm_backend: str = _env("LLM_BACKEND", "ollama")

    planner_k: int = _envi("PLANNER_K", 6)
    beam_width: int = _envi("BEAM_WIDTH", 3)
    depth_limit: int = _envi("DEPTH_LIMIT", 1)

    trigger_min_mw: float = _envf("TRIGGER_MIN_MW", 40.0)
    trigger_max_mw: float = _envf("TRIGGER_MAX_MW", 120.0)
    trigger_max_delta: float = _envf("TRIGGER_MAX_DELTA", 10.0)
    max_dr_mw_per_action: float = _envf("MAX_DR_MW_PER_ACTION", 15.0)
    agent_use_llm: bool = _env("AGENT_USE_LLM", "false").lower() in ("true", "1", "yes")


CONFIG = Config()
