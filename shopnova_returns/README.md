# ShopNova Returns Workflow — Prototype

A runnable prototype of the AI-powered return & refund workflow from the ShopNova case study. Faithful to the architecture: surgical LLM use, pure-code policy matrix, typed state, deterministic state transitions, audit log, observability.

## What this prototype demonstrates

- **Workflow over agent.** One Pydantic state object flows through a finite state machine. Handlers are scoped, narrow, and replaceable.
- **Policy as code.** `handlers/policy_evaluator.py` is the decision matrix in deterministic Python. The LLM never decides eligibility.
- **Surgical LLM use.** Classification (`handlers/classifier.py`) and photo extraction (`handlers/photo_validator.py`) are the only LLM-touching nodes. Both have a real Anthropic path and a deterministic mock for offline runs.
- **RED actions are explicit.** Refund execution is wrapped, idempotent, and never invoked by an LLM.
- **Audit log.** Every transition writes to an append-only audit log readable in <1 sec.

## Quick start

```bash
cd shopnova_returns
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the demo (5 sample returns flow through the workflow)
python main.py

# Run the tests
pytest -v
```

## Wiring up real Anthropic calls

By default, LLM calls return deterministic mock results so you can run the prototype with zero setup. To switch on real API calls:

```bash
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...
export USE_REAL_LLM=true
python main.py
```

The classifier uses Claude Haiku, the photo validator uses Claude Sonnet. Both fall back to mocks if the key is missing or `USE_REAL_LLM` is unset.

## Architecture map

```
main.py
    └── shopnova/workflow.py            # Orchestrator (state machine)
            ├── handlers/classifier.py          # LLM (Haiku)
            ├── handlers/photo_validator.py     # LLM (Sonnet, vision)
            ├── handlers/policy_evaluator.py    # PURE CODE — the heart
            ├── handlers/pickup_scheduler.py    # mock Delhivery
            ├── handlers/refund_executor.py     # RED — mock Razorpay
            ├── handlers/communication_drafter.py  # LLM-drafted messages
            └── handlers/escalation_router.py   # Human handoff
    └── shopnova/audit.py               # Immutable transition log
    └── shopnova/observability.py       # Structured logging
```

## What it deliberately omits

To stay readable in a single session, this prototype:
- Uses in-process state instead of Temporal (the workflow loop runs synchronously)
- Mocks all external partners (Delhivery, Bluedart, Razorpay, PayU, SES, Kaleyra)
- Stores audit log in-memory (production would write to BigQuery)
- Skips the shadow → canary → ramp rollout machinery

The structure makes each of those a swap-in, not a rewrite.

## Files of interest

The two files most worth reading:

1. `shopnova/handlers/policy_evaluator.py` — the policy matrix in code. This is what the LLM camp wanted to put in a prompt. It's here so finance and legal can read it.
2. `shopnova/workflow.py` — the state machine. Reads like the flowchart.
