# Demand-Response Basics

A substation's *trigger* is the load threshold (in MW) above which non-critical loads
(EV charging, HVAC pre-cooling, water heating, industrial flexible processes) are
paused. Lowering a trigger sheds load; raising it admits more.

## Recommended actions

- Drop the trigger of the most-stressed substation FIRST when neighbour spillover is
  expected. The neighbour can then absorb spillover with headroom.
- Avoid moving more than 8 MW in a single tick unless cascade risk is high.
- Use the chatbot to flag substations that serve critical load (hospitals, water
  pumps) — these always trigger a Policy-sensitive escalation.

## When to escalate

- Any substation pair that drifts together within 5 minutes of an earlier incident.
- Any plan whose Forecast disagrees with telemetry by more than 10 MW.
