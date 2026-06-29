"""Centralised config loader."""
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _envi(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, str(default)))
    except ValueError:
        return default


def _envf(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    ollama_base_url: str = _env("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = _env("OLLAMA_MODEL", "qwen2.5:3b")
    llm_backend: str = _env("LLM_BACKEND", "ollama")  # "ollama" or "mock"

    planner_k: int = _envi("PLANNER_K", 6)
    beam_width: int = _envi("BEAM_WIDTH", 3)
    depth_limit: int = _envi("DEPTH_LIMIT", 1)

    trigger_min_mw: float = _envf("TRIGGER_MIN_MW", 40.0)
    trigger_max_mw: float = _envf("TRIGGER_MAX_MW", 120.0)
    trigger_max_delta: float = _envf("TRIGGER_MAX_DELTA", 10.0)
    agent_use_llm: bool = _env("AGENT_USE_LLM", "false").lower() in ("true", "1", "yes")


CONFIG = Config()
