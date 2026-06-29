# Architecture — code to design map

This document maps the code in `src/grid_coordinator/` to the design we built
across capstone Checkpoints 1.1 through 6.1. If you've read the checkpoint
docs and the final 7.1 report, this file should feel like the table of
contents.

## One-tick walk-through

When you call `python scripts/run_demo.py`, here is what happens, step by
step, with the code path:

1. **Build the RAG store.** `rag/indexer.py` reads `data/runbooks/`,
   `data/physics_notes/`, and `data/seed_incidents.jsonl`. Each runbook
   section becomes a TF-IDF chunk with metadata (`source_type`,
   `substations`, `outcome_class`). `rag/store.py` wraps the index.

2. **Initialise the simulator.** `simulator.py` creates substations A, B, C
   with starting triggers of 95 MW and starting loads in the 70-80 MW range.
   The demo pre-warms a few ticks so the agent has telemetry history.

3. **Controller starts the tick.** `controller.py::run_tick()` runs the
   ReAct loop:
   - **Sense.** `sim.get_telemetry()` → 3 substations of telemetry.
   - **Validate.** `safety/input_validation.py` rejects NaN, out-of-range,
     stale-timestamp telemetry. Layer L1 of the safety stack.
   - **Forecast.** `agents/forecaster.py` projects the per-substation load
     peak over the next horizon and computes a cascade-risk score.
   - **Snapshot.** `mcp/state.py::tick_start_snapshot()` snapshots the
     simulator. Every ToT branch will branch from this copy.
   - **Retrieve.** `rag/retriever.py::search()` builds a query from the
     at-risk substations and pulls top-5 precedents through a metadata gate
     + similarity floor + MMR diversification.
   - **Plan.** `agents/planner.py::propose_plans()` calls the LLM (or its
     mock) with telemetry, forecasts, and retrieved precedents. Gets K
     candidate plans back as JSON.
   - **ToT.** `tot/beam.py::beam_search()` scores the seed plans, keeps
     top-3, extends each with one more SetTrigger, scores again, keeps
     top-3 again, repeats up to depth 4 or until a "good leaf" is hit.
     Scoring uses the four-term rubric: frequency margin (reward),
     over-shed, cascade risk, move size (all penalties).
   - **Safety.** `agents/safety.py::SafetyAgent.review()` re-checks the
     winning plan against operational bounds and rate limits (layer L5).
     It can clamp values into range or reject outright.
   - **Act.** `mcp/state.py::commit_to_real_simulator()` applies the chosen
     plan to the *real* simulator. This is the only place the real
     simulator is mutated per tick.
   - **Observe.** `sim.step()` advances the world; new telemetry feeds the
     reward and the audit log.

4. **Audit.** `audit.py::log_event()` writes a structured JSONL line for
   every interesting event: input-validation failure, safety rejection,
   tick summary, operator chat message.

## Five-agent split

| Agent | File | Role |
|---|---|---|
| Forecaster | `agents/forecaster.py` | Per-substation stress projection |
| Planner | `agents/planner.py` | K candidate action plans |
| Critic | `agents/critic.py` | Score each plan; LLM-as-judge tie-breaker |
| Safety / Guardrail | `agents/safety.py` | Final veto |
| Operator chatbot | `agents/operator_chat.py` | Two-way operator interface |

## Six-layer safety stack

| Layer | Code | What it does |
|---|---|---|
| L1 Input validation | `safety/input_validation.py` | NaN / range / staleness checks |
| L2 Bounds + rate limits | `safety/bounds.py` | Clamp to [min,max], cap delta per tick |
| L3 Tool access + RAG verify + MCP isolation | `controller.py` + `rag/retriever.py` + `mcp/state.py` | Only Forecaster reads raw telemetry; only Safety calls SetTrigger; RAG has similarity floor + metadata gate |
| L4 ToT Critic | `tot/beam.py` + `agents/critic.py` | Scores all candidates; rejects safety violations |
| L5 Safety / Guardrail | `agents/safety.py` | Last veto / clamp before actuation |
| L6 Fallback | `controller.py::run_tick()` | On any error, hold previous trigger |

## Seven evaluation metrics

`scripts/run_stress_test.py` computes:

- Safety-bound violations
- Near-misses (Safety clamps or rejects)
- Groundedness (recommendations that cite retrieved evidence)
- Robustness (% ticks where post-tick frequency stays in band)
- Latency p50 + p95
- Escalation rate
- Over-shed total

These are the same seven metrics named in Checkpoint 6.1 §2.

## MAESTRO seven-layer mapping (from Checkpoint 6.1)

| MAESTRO layer | Where it lives in code |
|---|---|
| Inputs | `safety/input_validation.py` |
| Model | `agents/critic.py` (LLM-as-judge tie-breaker) + the calibration metric |
| Memory | `rag/` (source verification) |
| Orchestration | `controller.py` + `tot/beam.py` + `mcp/state.py` |
| Execution environment | `safety/bounds.py` + simulator sandbox |
| Monitoring | `audit.py` + `api/server.py::/history` |
| Multi-agent | `agents/` package |

## Swap points (what's mock-now, real-later)

- **LLM.** `llm.py` defaults to Ollama. Swap `_ollama_chat()` for any
  OpenAI-compatible endpoint by changing two lines.
- **Embeddings + vector store.** `rag/store.py` uses TF-IDF + cosine. Swap
  for `sentence-transformers` + FAISS by replacing the `build()` and
  `search()` bodies.
- **MCP.** `mcp/state.py` is an in-process class. Replace with a real MCP
  server when you have multiple coordinators sharing state.
- **Forecaster.** `agents/forecaster.py` uses linear extrapolation. Replace
  with a learned time-series model (e.g., a small Prophet or N-BEATS model)
  for production.
