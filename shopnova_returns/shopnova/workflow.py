"""
The workflow orchestrator.

Reads like the flowchart in the case study. Walks a ReturnWorkflowState from
NEW to a terminal state by dispatching on the current state.

Pattern: each handler is a narrow, replaceable function. The orchestrator
does the bookkeeping (audit log, transitions, cost accumulation). Handlers
do their one job and return.

In production this is a Temporal workflow; activities are the handlers.
Here it runs synchronously in-process — same shape, easier to read.
"""

from __future__ import annotations

from decimal import Decimal

from .audit import audit_log
from .handlers import (
    classifier,
    communication_drafter,
    escalation_router,
    photo_validator,
    pickup_scheduler,
    refund_executor,
)
from .handlers.policy_evaluator import PolicyEvaluator
from .integrations.notifications import notify_seller, send_customer_message
from .observability import get_logger
from .state import (
    PHOTO_REQUIRED_CATEGORIES,
    TERMINAL_STATES,
    PhotoValidationResult,
    ReturnCategory,
    ReturnRequest,
    ReturnState,
    ReturnWorkflowState,
)

logger = get_logger(__name__)


# Safety: hard cap on iterations to prevent state-machine loops if a future
# change introduces one.
MAX_ITERATIONS = 30


def run(request: ReturnRequest, policy_version: str = "v1.0.0") -> ReturnWorkflowState:
    """Run a return through the workflow synchronously. Returns final state."""
    state = ReturnWorkflowState.from_request(request, policy_version=policy_version)
    policy = PolicyEvaluator(version=policy_version)

    _audit(state, state.state, "workflow", "Return filed by customer")
    logger.info("workflow_start", return_id=str(state.return_id),
                customer_text=state.customer_reason_text[:80])

    while state.state not in TERMINAL_STATES:
        state.iteration_count += 1
        if state.iteration_count > MAX_ITERATIONS:
            _transition(state, ReturnState.AMBIGUOUS_ROUTE_TO_HUMAN, "workflow",
                        "Max iterations exceeded — routing to human")
            break

        current = state.state
        if current == ReturnState.NEW:
            _step_classify(state)
        elif current == ReturnState.CLASSIFYING:
            _step_validate_photos(state)
        elif current == ReturnState.VALIDATING:
            _step_apply_policy(state, policy)
        elif current == ReturnState.ELIGIBLE:
            _step_schedule_pickup(state)
        elif current == ReturnState.INELIGIBLE:
            _step_notify_rejection(state)
        elif current == ReturnState.APPROVED:
            _step_schedule_pickup(state)
        elif current == ReturnState.PICKUP_SCHEDULED:
            _step_simulate_pickup(state)
        elif current == ReturnState.PICKED_UP:
            _step_simulate_inspection(state)
        elif current == ReturnState.QUALITY_PASS:
            _step_issue_refund(state)
        elif current == ReturnState.QUALITY_FAIL:
            _step_deny_refund(state)
        elif current == ReturnState.REFUND_INITIATED:
            _step_close_after_refund(state)
        elif current == ReturnState.REFUND_DENIED:
            _step_close_after_denial(state)
        elif current == ReturnState.REFUND_COMPLETED:
            _step_close(state)
        elif current == ReturnState.CUSTOMER_NOTIFIED:
            _step_close(state)
        else:
            # Unhandled state — route to human (safe default)
            _transition(state, ReturnState.AMBIGUOUS_ROUTE_TO_HUMAN, "workflow",
                        f"No handler for state {current.value}")

    logger.info("workflow_end",
                return_id=str(state.return_id),
                final_state=state.state.value,
                transitions=len(state.event_log),
                cost_inr=float(state.cost_so_far_inr))
    return state


# ---------------------------------------------------------------------------
# Per-state handlers (the steps the orchestrator dispatches to)
# ---------------------------------------------------------------------------


def _step_classify(state: ReturnWorkflowState) -> None:
    category, confidence, cost, mode = classifier.classify(state)
    state.classified_category = category
    state.classification_confidence = confidence
    _transition(
        state,
        ReturnState.CLASSIFYING,
        actor="classifier",
        note=f"Classified as {category.value} (conf={confidence}, mode={mode})",
        cost_delta_inr=cost,
    )

    if category == ReturnCategory.OTHER:
        _transition(state, ReturnState.AMBIGUOUS_ROUTE_TO_HUMAN, "classifier",
                    "Category=OTHER routes to human")
        ticket = escalation_router.escalate(state, "Unrecognized return category")
        logger.info("escalated", ticket_id=ticket.ticket_id, reason=ticket.reason)


def _step_validate_photos(state: ReturnWorkflowState) -> None:
    if state.classified_category in PHOTO_REQUIRED_CATEGORIES and state.customer_photos:
        evidence = photo_validator.validate(
            photo_urls=state.customer_photos,
            expected_category=state.classified_category,
        )
        state.photo_evidence = evidence
        _transition(
            state,
            ReturnState.VALIDATING,
            actor="photo_validator",
            note=f"Evidence strength: {evidence.overall_evidence_strength}",
            cost_delta_inr=evidence.cost_inr,
        )
    else:
        # No photos needed (or no photos provided for categories that don't require them)
        state.photo_evidence = PhotoValidationResult(
            photos=[], overall_evidence_strength="none", cost_inr=Decimal("0"),
        )
        _transition(state, ReturnState.VALIDATING, "workflow", "No photo validation needed")


def _step_apply_policy(state: ReturnWorkflowState, policy: PolicyEvaluator) -> None:
    decision = policy.evaluate(state)
    state.policy_decision = decision

    if decision.decision == "approve":
        _transition(state, ReturnState.APPROVED, "policy_evaluator", decision.reason)
    elif decision.decision == "partial":
        _transition(state, ReturnState.APPROVED, "policy_evaluator",
                    f"PARTIAL: {decision.reason}")
    elif decision.decision == "reject":
        _transition(state, ReturnState.INELIGIBLE, "policy_evaluator", decision.reason)
    elif decision.decision == "manual_review":
        _transition(state, ReturnState.AMBIGUOUS_ROUTE_TO_HUMAN, "policy_evaluator",
                    decision.reason)
        ticket = escalation_router.escalate(state, decision.reason)
        logger.info("escalated", ticket_id=ticket.ticket_id, reason=ticket.reason)


def _step_schedule_pickup(state: ReturnWorkflowState) -> None:
    pickup_id, scheduled_for = pickup_scheduler.schedule(state)
    state.pickup_id = pickup_id
    state.pickup_scheduled_for = scheduled_for
    _transition(state, ReturnState.PICKUP_SCHEDULED, "pickup_scheduler",
                f"Pickup {pickup_id} for {scheduled_for.isoformat()}")
    _draft_and_send(state, template="approved_pickup", context={
        "customer_name": "valued customer",
        "item_sku": state.item_sku,
        "pickup_date": scheduled_for.strftime("%Y-%m-%d"),
        "refund_amount": str(state.policy_decision.refund_amount),
    })


def _step_simulate_pickup(state: ReturnWorkflowState) -> None:
    # In production: PAUSED here until pickup webhook fires. In prototype: skip ahead.
    _transition(state, ReturnState.PICKED_UP, "logistics", "Pickup completed (simulated)")


def _step_simulate_inspection(state: ReturnWorkflowState) -> None:
    # In production: warehouse QC team fills inspection form. In prototype: pass.
    requires = state.policy_decision.requires_inspection if state.policy_decision else False
    if requires:
        state.inspection_passed = True
        state.inspection_notes = "Item received in returnable condition (simulated)"
        _transition(state, ReturnState.QUALITY_PASS, "warehouse_qc", state.inspection_notes)
    else:
        state.inspection_passed = True
        _transition(state, ReturnState.QUALITY_PASS, "workflow", "Inspection waived by policy")


def _step_issue_refund(state: ReturnWorkflowState) -> None:
    _transition(state, ReturnState.REFUND_INITIATED, "workflow",
                "Audit row before refund call")
    txn_id, completed_at, amount = refund_executor.execute_refund(state)
    state.refund_transaction_id = txn_id
    state.refund_completed_at = completed_at
    _transition(state, ReturnState.REFUND_COMPLETED, "refund_executor",
                f"Refund ₹{amount} (txn={txn_id})")
    _draft_and_send(state, template="refund_completed", context={
        "customer_name": "valued customer",
        "item_sku": state.item_sku,
        "refund_amount": str(amount),
    })


def _step_deny_refund(state: ReturnWorkflowState) -> None:
    _transition(state, ReturnState.REFUND_DENIED, "warehouse_qc",
                "Inspection failed; refund denied")


def _step_close_after_refund(state: ReturnWorkflowState) -> None:
    _transition(state, ReturnState.REFUND_COMPLETED, "workflow",
                "Refund completed; moving to close")


def _step_close_after_denial(state: ReturnWorkflowState) -> None:
    _transition(state, ReturnState.CLOSED, "workflow", "Closed after denial")


def _step_close(state: ReturnWorkflowState) -> None:
    # Notify seller on close
    notify_seller(
        seller_id=str(state.seller_id),
        message=f"Return {state.return_id} closed in state {state.state.value}",
    )
    _transition(state, ReturnState.CLOSED, "workflow", "Workflow complete")


def _step_notify_rejection(state: ReturnWorkflowState) -> None:
    reason = state.policy_decision.reason if state.policy_decision else "Not eligible"
    _draft_and_send(state, template="rejected", context={
        "customer_name": "valued customer",
        "item_sku": state.item_sku,
        "reason": reason,
    })
    _transition(state, ReturnState.REJECTED, "workflow", "Customer notified of rejection")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _draft_and_send(state: ReturnWorkflowState, template: str, context: dict) -> None:
    message, cost, mode = communication_drafter.draft(template, context)
    state.last_customer_message = message
    state.cost_so_far_inr += cost
    send_customer_message(customer_id=str(state.customer_id), message=message)
    logger.info("customer_message_sent",
                return_id=str(state.return_id),
                template=template,
                cost_inr=float(cost),
                mode=mode)


def _transition(
    state: ReturnWorkflowState,
    to_state: ReturnState,
    actor: str,
    note: str,
    cost_delta_inr: Decimal = Decimal("0"),
) -> None:
    state.record_transition(to_state, actor, note, cost_delta_inr=cost_delta_inr)
    _audit(state, to_state, actor, note, cost_delta_inr)


def _audit(
    state: ReturnWorkflowState,
    to_state: ReturnState,
    actor: str,
    note: str,
    cost_delta_inr: Decimal = Decimal("0"),
) -> None:
    audit_log.write(
        return_id=state.return_id,
        from_state=state.event_log[-1].from_state if state.event_log else ReturnState.NEW,
        to_state=to_state,
        actor=actor,
        note=note,
        cost_delta_inr=cost_delta_inr,
        workflow_version=state.workflow_version,
        policy_version=state.policy_version,
    )
