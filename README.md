# Grid Coordinator

An LLM-based multi-agent system that recommends per-substation demand-response
**triggers** (in MW) for *N* electrical substations on one shared transmission
network. Final capstone deliverable for the CMU Agentic AI program.

The system runs against a synthetic simulator and is fronted by a small
operator-chatbot UI. The LLM defaults to a local open-source model via
**[Ollama](https://ollama.com)**; a deterministic mock backend ships in the
box so reviewers can run everything without any LLM at all.

## Architecture (one-liner)

> Five agents (Forecaster, Planner, Critic, Safety, Operator-chatbot) over a
> shared MCP state, running a **ReAct** loop with **Tree-of-Thought** beam
> search at the *Decide* step and **RAG** retrieval from an event log +
> runbooks + physics notes corpus. Six-layer safety stack and seven-metric
> evaluation backed by an audit log.

The full design rationale is in `docs/ARCHITECTURE.md` (and in the capstone
checkpoints 2.1 → 6.1, plus the final 7.1 report).

## Quick start (no LLM needed)

Requires Python 3.10+.

```bash
git clone https://github.com/ad3665/grid-coordinator.git
cd grid-coordinator
python -m venv .venv
# Windows:           .venv\Scripts\activate
# macOS / Linux:     source .venv/bin/activate
pip install -e .

# Run the one-tick demo with the deterministic mock LLM:
$env:LLM_BACKEND="mock"     # PowerShell
# export LLM_BACKEND=mock    # bash
python scripts/run_demo.py
```

You'll see the agent: pull telemetry, retrieve precedents from the RAG layer,
generate K candidate plans, beam-search through them, run the Safety check,
and actuate.

## Run the chatbot UI

```bash
$env:LLM_BACKEND="mock"
uvicorn api.server:app --reload --app-dir src
# Open http://localhost:8000 in your browser
```

Click **Run one tick** to advance the simulator + agent by one control tick,
or **Auto-tick** to run continuously. The right panel is the **agentic operator
chatbot** — it can call tools to answer real questions. Try:

- *"plot the load on A, B and C for the last 20 ticks"* — generates and embeds a PNG plot
- *"what's the current telemetry?"* — calls `get_telemetry`
- *"show me the last 5 decisions"* — calls `get_history`
- *"why did you choose that plan?"* — calls `explain_tick` and returns the full decision trace

The tools the chatbot can call live in `src/grid_coordinator/tools.py`.
The tool-calling loop is in `src/grid_coordinator/agents/operator_chat.py`.

## Use a real open-source LLM (Ollama)

1. Install Ollama from <https://ollama.com>.
2. Pull a small open model:
   ```bash
   ollama pull qwen2.5:3b
   ```
3. Make sure the Ollama server is running (it auto-starts on most installs;
   verify at `http://localhost:11434`).
4. Set the backend and run:
   ```bash
   $env:LLM_BACKEND="ollama"
   $env:OLLAMA_MODEL="qwen2.5:3b"
   python scripts/run_demo.py
   ```

The code calls Ollama's HTTP API directly — no extra Python wrapper. If
Ollama is unreachable the client silently falls back to the mock LLM so the
demo still works.

Other small models that fit on a typical laptop: `llama3.2:3b`,
`phi3.5:3.8b`, `gemma2:2b`.

## Run a sample evaluation

```bash
python scripts/run_stress_test.py
```

Runs 50 ticks under synthetic stress (load spike + sensor noise) and prints
the seven metrics: safety violations, near-misses, groundedness, robustness,
latency (p50 and p95), escalation rate, and over-shed.

## Project layout

```
grid-coordinator/
├── README.md                     ← you are here
├── GITHUB_SETUP.md               ← step-by-step push-to-GitHub guide
├── docs/ARCHITECTURE.md          ← code-to-design map
├── data/
│   ├── runbooks/                 ← synthetic operator runbooks (Markdown)
│   ├── physics_notes/            ← Kirchhoff coupling, frequency limits
│   └── seed_incidents.jsonl      ← seed episodic memory
├── src/
│   ├── grid_coordinator/
│   │   ├── simulator.py          ← per-substation telemetry + control API
│   │   ├── llm.py                ← Ollama client + mock fallback
│   │   ├── controller.py         ← main ReAct + ToT control loop
│   │   ├── config.py             ← env-driven config
│   │   ├── audit.py              ← audit log + observability
│   │   ├── agents/               ← Forecaster, Planner, Critic, Safety, Operator
│   │   ├── rag/                  ← TF-IDF vector store + indexer + retriever
│   │   ├── tot/                  ← Tree-of-Thought beam search
│   │   ├── safety/               ← input validation, bounds, SafetyCheck
│   │   └── mcp/                  ← MCP-style state + per-branch sandboxes
│   └── api/server.py             ← FastAPI backend for the chatbot UI
├── ui/index.html                 ← single-file operator chatbot UI
├── scripts/
│   ├── run_demo.py               ← one-tick demo
│   └── run_stress_test.py        ← 50-tick evaluation
└── tests/                        ← pytest unit tests
```

## Mapping code → design

| Design concept (checkpoint) | Code |
|---|---|
| Simulator + control API (Checkpoint 1.1) | `simulator.py` |
| ReAct loop (2.1) | `controller.py` |
| Memory: short-term + long-term (2.1) | `controller.py` + `rag/` + `mcp/` |
| RAG retrieval with similarity floor + metadata gate (3.1) | `rag/retriever.py` |
| Tree-of-Thought beam search (4.1) | `tot/beam.py` |
| MCP per-branch sandboxes (4.1) | `mcp/state.py` |
| Five-agent split (5.1) | `agents/` |
| Safety stack (six layers, 6.1) | `safety/` + `controller.py` |
| Audit log + observability (6.1) | `audit.py` |
| Operator chatbot (5.1) | `agents/operator_chat.py` + `api/server.py` + `ui/index.html` |

## Tests

```bash
pytest -q
```


## Performance evaluation

The project ships a benchmark harness that compares four operating modes on
each stress scenario:

| Mode | What it represents |
|---|---|
| `no_agent` | Baseline: no intervention, pure simulation |
| `oracle` | Hand-tuned scenario-aware plan that *knows the future load curve* (ceiling) |
| `heuristic` | The deterministic agent (`AGENT_USE_LLM=false`, default) |
| `llm_react` | The full LLM-in-the-loop agent (`AGENT_USE_LLM=true`, opt-in, slow) |

### Damage function

For each run we compute a single damage score (lower = better):

```
damage = 1.0 × total_shed_mw
       + 50.0 × peak_freq_excursion_hz   (1 Hz ≈ 50 MW equivalent)
       + 20.0 × cascade_events
```

### Performance score

For an agent run:

```
score = (baseline_damage − agent_damage) / (baseline_damage − oracle_damage)
```

- `0.0` — agent matched the no-agent baseline (did nothing useful)
- `1.0` — agent matched the oracle ceiling (perfect)
- `<0` — agent made things worse than no intervention
- `>1` — agent beat the oracle (oracle was sub-optimal for that scenario)

When the oracle isn't actually better than the baseline (which can happen if
the simulator's natural recovery is stronger than any preemptive shedding can
help with), the score is reported as `null` and we report
`*_improvement_over_baseline` directly (positive = agent helped, negative = agent hurt).

### Running the benchmark

From the project root:

```powershell
# Fast: all scenarios, heuristic agent only (~5 seconds)
python scripts/run_benchmark.py

# Slow but full: also runs the LLM-ReAct agent (~30-180 seconds per scenario)
python scripts/run_benchmark.py --include-llm

# Single scenario, custom tick count
python scripts/run_benchmark.py --scenario demand_spike_one --ticks 30
```

Detailed JSON is written to `benchmark_results.json`. Use the chatbot
(`benchmark heat_wave`) for a one-shot result with a bar chart embedded in
the reply.

### Honest finding

In the simulator as currently tuned, the natural cascade dynamics are mild
enough that preemptive trigger lowering often costs more shed than it saves.
That means the heuristic agent (and the hand-tuned oracle) frequently score
*below* the baseline. This is itself a useful finding for the project — it
shows the metric framework working, identifies that the simulator needs
either more cascade-prone dynamics or larger-scale scenarios for the agent's
value to clearly dominate, and gives a concrete target for follow-up
tuning. The `demand_spike_one` scenario is the one case where the heuristic
agent reliably improves over the baseline.

## Limitations

Honest version, from the final report:

- **Cold-start episodic memory** — five seed incidents only; real deployment
  would need months of operating data.
- **Mock LLM is deterministic** — useful for CI, but the *quality* of
  planner-critic reasoning depends on a real model. Use Ollama or swap in any
  OpenAI-compatible endpoint.
- **TF-IDF retrieval** — fine for a tiny corpus; swap in
  `sentence-transformers` + FAISS for production.
- **In-process "MCP"** — we implement the per-branch sandbox pattern in a
  Python class rather than as a real MCP server. Same isolation guarantees,
  no inter-process wiring.

## License

MIT (see `LICENSE`).
