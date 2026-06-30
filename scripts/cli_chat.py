"""Interactive CLI chat — same backend as the FastAPI/browser chatbot,
but runs entirely in the terminal. No browser, no Ollama race conditions.

Usage:
    cd C:\\Users\\dutta\\OneDrive - XRCOMM\\Documents - XRCOMM\\LLM work\\grid-coordinator
    .\\.venv\\Scripts\\Activate.ps1

    # Default: mock LLM — instant, deterministic, safest for demo recording
    python scripts/cli_chat.py

    # Optional: real local LLM (slower, more flexible)
    $env:OLLAMA_MODEL = "qwen2.5:7b"
    python scripts/cli_chat.py --llm

For the demo, use SLASH COMMANDS — they bypass the LLM entirely and call
the tools directly. They never get the routing wrong.

    /run <scenario> [ticks]    run a scenario, default 25 ticks
    /forecast                  what's coming — at-risk substations + horizon
    /history [n]               last N tick decisions, default 10
    /plot [S01 S02 ...]        plot loads/triggers; default first 5 substations
    /explain [tick]            decision trace for a tick (default: latest)
    /tick [n]                  run N raw ticks (default 1)
    /telemetry                 current per-substation snapshot
    /scenarios                 list available scenarios
    /help                      show this help
    /quit                      exit

You can also type questions in plain English — they go through the agent
backend with the mock LLM. Slash commands are more reliable for recorded demos.
"""
from __future__ import annotations

import argparse
import base64
import os
import shlex
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# Parse args FIRST, then set env vars BEFORE importing grid_coordinator.
# config.Config is loaded at import time, so env vars must be set before then.
_parser = argparse.ArgumentParser(description="Interactive CLI chat for grid coordinator")
_parser.add_argument("--llm", action="store_true",
                     help="Use real local LLM (Ollama). Default: mock (instant + deterministic).")
_args, _ = _parser.parse_known_args()

if not _args.llm:
    os.environ["LLM_BACKEND"] = "mock"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grid_coordinator.audit import reset_log
from grid_coordinator.agents.operator_chat import operator_message
from grid_coordinator.controller import GridCoordinatorController
from grid_coordinator.llm import warm_up_ollama
from grid_coordinator.rag.indexer import Indexer
from grid_coordinator.rag.retriever import Retriever
from grid_coordinator.rag.store import VectorStore
from grid_coordinator.simulator import Simulator, SCENARIOS
from grid_coordinator.tools import run_tool


PLOT_DIR = Path("cli_plots")


class _Spinner:
    """Tiny background spinner that prints `thinking |/-\\` while LLM call runs."""
    def __init__(self, msg: str = "thinking"):
        self.msg = msg
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=1)
        # Clear the spinner line
        sys.stdout.write("\r" + " " * (len(self.msg) + 8) + "\r")
        sys.stdout.flush()

    def _run(self):
        frames = "|/-\\"
        i = 0
        t0 = time.time()
        while not self._stop.is_set():
            elapsed = time.time() - t0
            sys.stdout.write(f"\r  {self.msg} {frames[i % 4]}  ({elapsed:4.1f}s)")
            sys.stdout.flush()
            i += 1
            time.sleep(0.15)


def _build_controller() -> GridCoordinatorController:
    store = VectorStore()
    indexer = Indexer(store)
    indexer.load_runbooks("data/runbooks")
    indexer.load_physics_notes("data/physics_notes")
    indexer.load_seed_incidents("data/seed_incidents.jsonl")
    store.build()
    retriever = Retriever(store)
    sim = Simulator(substations=[f"S{i+1:02d}" for i in range(20)], seed=42)
    return GridCoordinatorController(sim, retriever)


def _save_artifact(artifact: dict, idx: int) -> Path | None:
    if artifact.get("type") != "image":
        return None
    PLOT_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%H%M%S")
    fmt = artifact.get("format", "png")
    fname = PLOT_DIR / f"plot_{ts}_{idx}.{fmt}"
    fname.write_bytes(base64.b64decode(artifact["data"]))
    return fname


HELP_TEXT = """
Slash commands (recommended for demo — bypass LLM, always work):
  /run <scenario> [ticks]    run a scenario, default 25 ticks
                             e.g.  /run predictable_peak_storm 25
                                   /run fakeout_storm 50
                                   /run shifted_cluster
  /forecast                  show at-risk substations + horizon
  /history [n]               last N tick decisions, default 10
  /plot [S01 S02 ...]        plot loads/triggers; default first 5 substations
  /explain [tick]            decision trace for a tick (default: latest)
  /tick [n]                  run N raw ticks with default load (default 1)
  /telemetry                 current per-substation snapshot
  /scenarios                 list available scenarios
  /help                      show this help
  /quit                      exit

Plain-English questions also work (go through the mock LLM router):
  what is the current state of the grid
  show me the recent decisions
  forecast which substations are at risk
"""


def _print_tool_result(result, dt: float) -> None:
    print(f"  [tool: {result.tool}({result.args})  ·  {dt*1000:.0f} ms]")
    # Parse the summary for pretty-printing
    import json as _json
    try:
        payload = _json.loads(result.summary_for_llm)
    except Exception:
        print(f"  {result.summary_for_llm}")
        return
    # Pretty-print key facts, then dump the full payload
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(v, (list, dict)):
                print(f"  {k}: {_json.dumps(v, indent=2)[:600]}")
            else:
                print(f"  {k}: {v}")
    else:
        print(f"  {payload}")
    # Save any artifacts (plots)
    for i, art in enumerate(result.artifacts or []):
        path = _save_artifact(art, i)
        if path:
            print(f"  [saved plot -> {path}]")


def _handle_slash(line: str, ctx: dict, controller: GridCoordinatorController, recent: list) -> bool:
    """Returns True if `line` was a slash command (handled), False otherwise."""
    parts = shlex.split(line)
    cmd = parts[0]
    args = parts[1:]

    if cmd in ("/quit", "/q", "/exit"):
        raise SystemExit(0)
    if cmd == "/help":
        print(HELP_TEXT)
        return True
    if cmd == "/scenarios":
        print("Available scenarios:")
        for s in sorted(SCENARIOS):
            print(f"  - {s}")
        return True

    if cmd == "/tick":
        n = int(args[0]) if args else 1
        for _ in range(n):
            summary = controller.run_tick()
            recent.append(summary)
            if len(recent) > 200:
                recent.pop(0)
        last = recent[-1] if recent else {}
        print(f"  ran {n} tick(s). Latest tick={last.get('tick')} "
              f"freq_avg={last.get('post_frequency_avg')} "
              f"chosen_plan={last.get('chosen_plan')}")
        return True

    if cmd == "/run":
        if not args:
            print("  usage: /run <scenario> [ticks]")
            return True
        scenario = args[0]
        ticks = int(args[1]) if len(args) > 1 else 25
        if scenario not in SCENARIOS:
            print(f"  unknown scenario: {scenario}")
            print(f"  available: {', '.join(sorted(SCENARIOS))}")
            return True
        t0 = time.time()
        result = run_tool("run_scenario", {"scenario": scenario, "ticks": ticks}, ctx)
        _print_tool_result(result, time.time() - t0)
        return True

    if cmd == "/forecast":
        t0 = time.time()
        result = run_tool("forecast_now", {"top_n": int(args[0]) if args else 5}, ctx)
        _print_tool_result(result, time.time() - t0)
        return True

    if cmd == "/history":
        n = int(args[0]) if args else 10
        t0 = time.time()
        result = run_tool("get_history", {"n": n}, ctx)
        _print_tool_result(result, time.time() - t0)
        return True

    if cmd == "/plot":
        subs = args or [f"S{i+1:02d}" for i in range(5)]
        t0 = time.time()
        result = run_tool("plot_loads", {"substations": subs, "last_n_ticks": 30}, ctx)
        _print_tool_result(result, time.time() - t0)
        return True

    if cmd == "/explain":
        tick_arg = {"tick": int(args[0])} if args else {}
        t0 = time.time()
        result = run_tool("explain_tick", tick_arg, ctx)
        _print_tool_result(result, time.time() - t0)
        return True

    if cmd == "/telemetry":
        t0 = time.time()
        result = run_tool("get_telemetry", {}, ctx)
        _print_tool_result(result, time.time() - t0)
        return True

    print(f"  unknown command: {cmd} — type /help")
    return True


def main() -> None:
    print("=" * 70)
    print("Grid Coordinator — interactive CLI")
    print("=" * 70)
    print("Building controller (loading RAG, simulator, agents)...")
    reset_log()
    controller = _build_controller()
    recent: list = []
    ctx = {
        "sim": controller.sim,
        "recent": recent,
        "controller": controller,
        "scenarios_available": SCENARIOS,
    }
    backend = os.environ.get("LLM_BACKEND", "ollama")
    if backend == "mock":
        label = "mock (instant, deterministic)"
        print(f"Ready. Backend={label}. Type /help for commands. /quit to exit.")
    else:
        model_name = os.environ.get('OLLAMA_MODEL', 'qwen2.5:3b')
        label = f"ollama / {model_name}"
        print(f"Backend={label}. Warming up Ollama (one-time, may take ~30s for cold start)...")
        with _Spinner("warming up model"):
            ok, reply = warm_up_ollama()
        if ok:
            print(f"  warm-up ok — model replied: '{reply}'")
        else:
            print(f"  WARN: warm-up failed: {reply}")
            print(f"  Falling back to mock. Either start Ollama (`ollama serve`)")
            print(f"  and `ollama pull {model_name}`, or rerun without --llm.")
            os.environ["LLM_BACKEND"] = "mock"
        print(f"Ready. Type /help for commands. /quit to exit.")
    print("-" * 70)
    use_spinner = (backend != "mock")

    while True:
        try:
            line = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        # Slash commands bypass the LLM entirely
        if line.startswith("/"):
            try:
                _handle_slash(line, ctx, controller, recent)
            except SystemExit:
                break
            except Exception as e:
                print(f"  [error] {type(e).__name__}: {e}")
            print("-" * 70)
            continue

        # Plain English: go through the agent's tool-call loop
        t0 = time.time()
        try:
            if use_spinner:
                with _Spinner("agent thinking"):
                    result = operator_message(line, ctx)
            else:
                result = operator_message(line, ctx)
        except Exception as e:
            print(f"  [error] {type(e).__name__}: {e}")
            print("-" * 70)
            continue
        dt = time.time() - t0

        if result.tool_calls:
            tcs = ", ".join(f"{t['tool']}({t['args']})" for t in result.tool_calls)
            unit = "s" if dt >= 1 else "ms"
            val = f"{dt:.1f}" if dt >= 1 else f"{dt*1000:.0f}"
            print(f"  [tools: {tcs}  ·  {val} {unit}]")

        print("bot >", result.reply)

        for i, art in enumerate(result.artifacts or []):
            path = _save_artifact(art, i)
            if path:
                print(f"  [saved plot -> {path}]")

        print("-" * 70)


if __name__ == "__main__":
    main()
