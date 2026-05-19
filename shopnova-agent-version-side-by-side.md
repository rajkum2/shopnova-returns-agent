# The Agent Version — What Would Have Happened

The product team's debate had two camps. The workflow won, but the agent camp wasn't crazy. Their pitch was real: smaller codebase, more flexibility, less rigid coupling to the policy matrix. Before we declare them wrong, let's actually build their version. Same problem, same volume, same SLAs. Then we'll put the two systems side by side and look at where the differences actually live.

## The Agent Design

The agent camp's architecture fits on one line:

```
RETURN_REQUEST → AGENT_LOOP(tools, policy_in_prompt) → OUTCOME
```

One agent. One system prompt. ~12 tools. Claude Sonnet for the loop (Haiku doesn't have the reasoning headroom to plan across multi-step tool use reliably). The agent reads the request, decides what to look up, decides what to do, and emits actions until it reaches a terminal state.

**The tool surface:**

| Tool | Purpose | Type |
|---|---|---|
| `get_order(order_id)` | Pull order details | READ |
| `get_customer_history(customer_id)` | Returns history, fraud flags | READ |
| `get_return_policy(category, region)` | Fetch current policy text | READ |
| `analyze_photos(urls)` | Vision analysis of customer photos | READ |
| `check_fraud_signals(customer_id)` | Fraud score | READ |
| `schedule_pickup(address, partner_pref)` | Book reverse logistics | YELLOW |
| `issue_refund(order_id, amount, method)` | Execute refund | RED |
| `send_customer_message(template, vars)` | Email/SMS the customer | YELLOW |
| `notify_seller(seller_id, return_id, msg)` | Notify the seller | YELLOW |
| `escalate_to_human(reason, context)` | Hand off to CS agent | YELLOW |
| `log_decision(decision, reason, evidence)` | Write audit row | GREEN |
| `close_return(state, summary)` | Terminate the workflow | YELLOW |

**The system prompt (abbreviated):**

```
You are a returns specialist at ShopNova. When a customer files
a return, your job is to investigate, decide whether to approve,
and execute the resolution.

Available tools: [12 tools listed with schemas]

Policies to follow:
- Returns are accepted within 30 days of delivery
- Fashion items have a 14-day "size/fit" window with free pickup
- Defects require photo evidence with visible damage
- High-value returns (>₹15,000) require human approval via
  escalate_to_human, never auto-approve
- Customers with 4+ returns this quarter need fraud review first
- Change-of-mind returns >₹2,000 carry a 10% restocking fee
- Change-of-mind returns <₹2,000 are free but customer pays
  return shipping
- Outside-window returns (>30 days) must be rejected with a
  store-credit suggestion at 80% value
- … [42 more lines of policy]

Always:
1. Log your decision before executing irreversible actions
   (issue_refund especially).
2. Use escalate_to_human if any condition is ambiguous.
3. Notify both customer and seller on state transitions.
4. Close the return when the lifecycle is complete (or paused
   waiting on logistics).
```

That's the whole design. It's elegant on paper — one LLM, one prompt, one loop. Let me show you what happens when it runs.

## A Sample Trace

Customer files a return: *"The kurta is too tight, can I exchange or get a refund?"* Two photos attached. Order delivered 4 days ago, item price ₹1,800, customer's 2nd return this quarter, fashion category.

The agent loop processes this:

```
TURN 1  (in: 4,800 tok, out: 380 tok)
Reasoning: "Size issue on fashion. I need order details, customer
history, and then to look at the photos before deciding."
→ get_order(order_id=abc-123)
← {sku, price=1800, delivered_at, category: "fashion", ...}

TURN 2  (in: 5,400 tok, out: 240 tok)
Reasoning: "4 days post-delivery, fashion. Now customer history
for fraud signals."
→ get_customer_history(customer_id=xyz)
← {returns_this_quarter: 2, lifetime_returns: 8, fraud_score: 0.12}

TURN 3  (in: 6,100 tok, out: 290 tok)
Reasoning: "Below the 4-return fraud threshold. Let me confirm
this is a genuine size issue from the photos."
→ analyze_photos(urls=[p1, p2])
← {photos: [...], evidence: "size mismatch visible, item unworn"}

TURN 4  (in: 7,800 tok, out: 410 tok)
Reasoning: "Size/fit on fashion within 14-day window. Policy says
auto-approve, free pickup, full refund. Let me pull the exact
policy text to be safe."
→ get_return_policy(category="size_fit", region="IN")
← {policy_text: "Size/fit returns on fashion items delivered..."}

TURN 5  (in: 9,200 tok, out: 350 tok)
Reasoning: "Confirmed: auto-approve. Logging decision before
scheduling anything."
→ log_decision(decision="approve", reason="...", evidence=...)
← {audit_id: "AUD-78934"}

TURN 6  (in: 10,100 tok, out: 280 tok)
Reasoning: "Schedule pickup at customer address."
→ schedule_pickup(address=..., partner_pref="delhivery")
← {pickup_id: "PKP-1199", scheduled_for: "2026-05-22"}

TURN 7  (in: 11,000 tok, out: 320 tok)
Reasoning: "Notify customer of approval and pickup window."
→ send_customer_message(template="approved_pickup", vars=...)
← {delivery_receipt: "MSG-..."}

TURN 8  (in: 11,800 tok, out: 290 tok)
Reasoning: "Should I notify the seller now, or after pickup?
The instructions say notify on transitions, so now."
→ notify_seller(seller_id=..., return_id=..., message=...)
← {ack: true}

TURN 9  (in: 12,500 tok, out: 180 tok)
Reasoning: "All parties notified. State is PICKUP_SCHEDULED. The
refund happens post-inspection, so I'll pause here, not close."
→ close_return(state="PICKUP_SCHEDULED", summary="...")
← {receipt: "CLR-..."}
```

Nine turns. Cumulative input tokens: ~79K. Output tokens: ~2,740. At Sonnet's pricing, that's roughly **₹17 per return**.

The workflow processed the same return in 6 deterministic steps. Cost: **₹2.40**.

That ratio holds across categories. Some agent runs come in cheaper (5 turns, clean reasoning). Some come in much more expensive — 15-20 turns when the agent gets confused about a defect photo and re-asks itself the question, or when it second-guesses a policy clause and pulls the policy text twice. The average sits around **₹16-22 per return**.

## The Agent Loop in Code

Here is the entire implementation of the agent. For honesty.

```python
from anthropic import Anthropic
from decimal import Decimal
import json

AGENT_SYSTEM_PROMPT = """..."""  # ~3,200 tokens

AGENT_TOOLS = [
    {"name": "get_order", "description": "...", "input_schema": {...}},
    {"name": "get_customer_history", "description": "...", "input_schema": {...}},
    # ... 10 more tools
]

async def run_return_agent(return_request: ReturnRequest) -> AgentOutcome:
    client = Anthropic()
    messages = [{
        "role": "user",
        "content": f"""A customer has filed a return.
Return ID: {return_request.return_id}
Customer's message: {return_request.customer_text}
Photos: {return_request.photos}
Order ID: {return_request.order_id}

Please investigate and resolve."""
    }]

    total_cost = Decimal("0")
    turn = 0
    max_turns = 25  # hard cap to prevent runaways

    while turn < max_turns:
        turn += 1
        response = await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2000,
            system=AGENT_SYSTEM_PROMPT,
            tools=AGENT_TOOLS,
            messages=messages,
        )
        total_cost += _compute_cost(response.usage)

        if response.stop_reason == "end_turn":
            break

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = await dispatch_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    })
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})
            continue

        break  # unexpected stop reason — log and exit

    return AgentOutcome(
        final_state=_extract_final_state(messages),
        turns=turn,
        cost_inr=total_cost,
        full_trace=messages,
    )
```

About 50 lines. The workflow build was thousands. So the agent is cheaper to operate, right? Less code, less maintenance, less surface area.

This is the trap. Implementation cost is not operating cost. Let me lay them next to each other.

## Side-by-Side

| Dimension | Workflow | Agent |
|---|---|---|
| **Lines of code (handlers + orchestration)** | ~4,200 | ~600 |
| **System prompt size** | 200-400 tok per handler | ~3,200 tok every turn |
| **LLM cost per return (avg)** | ₹1.50 | ₹18 |
| **LLM cost / month @ 18K returns** | ₹27,000 | ₹3.24 lakh |
| **LLM cost / year** | ~₹3.2 lakh | ~₹39 lakh |
| **p50 latency (auto-resolve)** | 4 sec | 38 sec |
| **p95 latency** | 12 sec | 95 sec |
| **Deterministic on identical input** | Yes | No (~3-5% variance) |
| **Auditable decision trail** | Rule + inputs → outcome | Reasoning trace |
| **CI eval runtime** | 90 sec | ~2 hr (N=5 replays) |
| **CI eval variance** | 0% | 3-5% run-to-run |
| **Policy change deploy time** | Minutes (one PR) | Hours (prompt rewrite + full eval) |
| **Failure blast radius** | One handler, scoped | Whole loop, compounds across turns |
| **Hallucinated tool calls observed in 4-week shadow** | 0 (typed schema) | 27 (4 with monetary impact) |
| **"Why did the system do X?" answerable in 30 sec** | Yes | No (read the trace) |

Read that table twice. The agent costs 12× more to run, takes 8× longer per return, and produces decisions that don't replay deterministically. In exchange, you save 3,600 lines of orchestration code that you would have written once.

## Where the Risks Actually Live

The cost difference is the easy part to argue. The risk difference is where the conversation usually ends.

**It re-derives policy on every run.** The agent reads the policy in its system prompt and reasons about it case-by-case. The workflow looks it up in a table. When policy changes — and at ShopNova, the matrix updates roughly monthly — you update one cell in the workflow's config and ship a 4-line PR with unit tests. With the agent, you rewrite the prompt and hope the model interprets the new clause the same way across thousands of edge cases. Then you run the full eval suite to find out.

**It cannot be audited deterministically.** *"The agent decided to approve"* is a sentence that ends with a reasoning trace, not a rule citation. In a Consumer Court inquiry under the Consumer Protection Act 2019, the auditable record needs to be *"the system applied rule 3.2.1 because conditions A, B, C were met."* A workflow gives you that. An agent gives you a chain-of-thought, which a regulator does not consider a policy.

**It hallucinates tool calls.** In the 4-week shadow test the agent camp ran, the agent called `issue_refund` with an amount of ₹1,500 on an item that cost ₹1,800 — with no documented basis for the ₹300 deduction. The reasoning trace said *"applying a small partial deduction seems fair given the customer's history."* That rule does not exist. The workflow does not invent restocking fees because the workflow's restocking fees are integers in a config file.

**Eval is structurally harder.** The classifier eval runs in 60 seconds, deterministically, on every PR. The agent eval has to replay full multi-turn traces, score downstream decisions, and average over N runs because the same input produces different traces. The team measured: eval suite went from 90 seconds to nearly 2 hours, with 3-5% variance run-to-run — which means CI cannot reliably gate on a 1% accuracy regression.

**Failure modes compound across turns.** When the classifier returns the wrong category in the workflow, the wrong policy branch fires and the worst case is one mis-bucketed return — which gets caught by replay tests. When the agent picks the wrong tool in turn 4, the next 8 turns are working from corrupted state, and the model confidently rationalizes its way to outcomes the team didn't predict. Two examples from the shadow run:

- *Customer claims wrong item, photos are blurry.* Agent calls `analyze_photos`, gets back `"unable to verify"`, then in the next turn calls `get_customer_history`, sees a clean record, and approves anyway with the reasoning *"customer history is strong, photos are inconclusive but customer's claim is plausible."* This is not policy. Policy says weak photo evidence → human review.
- *High-value return (₹22,000 laptop).* Agent reads the policy threshold (₹15,000), recognizes it should escalate, but then in the same turn calls `analyze_photos` first, gets a clear damage signal, and reasons itself into *"the damage is clear so this is straightforward enough to approve directly."* The policy is "high-value, regardless of category, requires human review." The agent decided "regardless of category" had an implicit "unless clear" rider. It does not.

The workflow could not produce either outcome because the workflow does not reason about policy. The workflow checks `if state.is_high_value: return _manual_review(...)` — a line of code that does not invent exceptions.

## Where the Agent Would Have Been Right

To be fair to the agent camp: there is one category where they were correct.

The **OTHER** bucket — the 4% of returns that don't fit any defined category. *"My toddler scribbled on the box, will you take it back?"* *"I ordered this for a wedding that was canceled because of a death in the family, please consider as a special case."* *"The seller messaged me directly and said I should return it through this special channel."*

These don't fit a flowchart because they're not flowchart problems. They need judgment, empathy, and the ability to compose a novel response. A workflow can route them to a human, which is what ShopNova does. But a *bounded agent* — narrow scope, narrow tool surface, hard cost ceiling, escalation tripwire — could handle 60-70% of them faster and cheaper than a human.

That's the hybrid pattern. Not "workflow or agent," but "workflow with one bounded agent embedded at the routing point where flowcharts run out." We'll build it in the next section.

## The Takeaway

The agent version is shorter to write. It is also:

- 12× more expensive per return
- 8× slower
- Non-deterministic in a domain that requires defensible decisions
- Harder to evaluate
- Harder to change safely
- Capable of inventing policy that does not exist

If ShopNova had shipped the agent version, the savings vs. the manual baseline would have been roughly ₹1.5 crore/year instead of ₹1.84 crore/year — a quarter of the gain absorbed by LLM costs alone. The fraud-detection gains would have been smaller (the agent doesn't apply fraud thresholds consistently). And the first Consumer Court inquiry citing *"the AI rejected my return"* would have produced a reasoning trace, not a rule citation, which is precisely the legal posture the workflow exists to avoid.

The right question was never *"workflow or agent."* It was *"where does the decision live?"* For returns, the decision lives in a policy matrix that finance, legal, and CS leadership sign off on. The LLM's job is to read the customer's request and look at the photos. The matrix's job is to decide. Confusing those two is what the agent version did.

A workflow makes the boundary explicit. The agent makes it implicit, and the implicit boundary is the one that fails in production.
