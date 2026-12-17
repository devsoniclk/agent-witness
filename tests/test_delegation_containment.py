"""A delegated grant may only narrow what it received, and receipts must come
from the key their grant was issued to."""

from dataclasses import replace

import pytest

from agent_witness.delegation import DelegationDAGVerifier, create_delegation_grant
from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.signer import AgentSigner


def _chain(child_budget=25.0, child_expiry=1800.0, parent_budget=100.0, parent_expiry=3600.0):
    root, sub, worker = AgentSigner(), AgentSigner(), AgentSigner()
    g1 = create_delegation_grant(
        root, "root", "sub1", sub.pubkey_hex, ["web_search", "math"],
        expires_in_seconds=parent_expiry, max_budget_usd=parent_budget,
    )
    g2 = create_delegation_grant(
        sub, "sub1", "worker1", worker.pubkey_hex, ["web_search"],
        expires_in_seconds=child_expiry, max_budget_usd=child_budget,
    )
    return root, sub, worker, [g1, g2]


def _verify(grants, **kwargs):
    return DelegationDAGVerifier.verify_lineage(root_agent_id="root", grants=grants, **kwargs)


def _receipt(signer, agent_id="worker1", *steps):
    engine = WitnessEngine(agent_id=agent_id, signer=signer)
    for step_type, content in steps or [(StepType.TOOL_CALL, {"tool_name": "web_search", "cost_usd": 1.0})]:
        engine.record_step(step_type, content)
    return engine.finalize()


def test_valid_chain_with_pinned_root():
    root, _, worker, grants = _chain()
    report = _verify(grants, action_receipts=[_receipt(worker)], root_pubkey=root.pubkey_hex)
    assert report.is_valid, report.violations


def test_self_signed_root_grant_fails_when_root_is_pinned():
    root, _, _, grants = _chain()
    impostor, sub = AgentSigner(), AgentSigner()
    forged = create_delegation_grant(impostor, "root", "sub1", sub.pubkey_hex, ["*"])
    report = _verify([forged], root_pubkey=root.pubkey_hex)
    assert not report.is_valid
    assert any("pinned root public key" in v for v in report.violations)


def test_unpinned_root_is_noted():
    _, _, _, grants = _chain()
    report = _verify(grants)
    assert report.is_valid
    assert any("not pinned" in line for line in report.audit_trail)


def test_child_cannot_outlive_its_parent():
    _, _, _, grants = _chain(child_expiry=7200.0)
    report = _verify(grants)
    assert any("expires after its parent" in v for v in report.violations)


@pytest.mark.parametrize("child_budget", [500.0, None])
def test_child_cannot_outspend_its_parent(child_budget):
    _, _, _, grants = _chain(child_budget=child_budget)
    report = _verify(grants)
    assert any("budget exceeds its parent" in v for v in report.violations)


def test_receipt_from_another_key_is_rejected():
    _, _, _, grants = _chain()
    impostor = AgentSigner()
    report = _verify(grants, action_receipts=[_receipt(impostor)])
    assert any("not signed by the key" in v for v in report.violations)


def test_tampered_receipt_is_rejected():
    _, _, worker, grants = _chain()
    receipt = _receipt(worker)
    tampered = replace(receipt, step_count=receipt.step_count + 1)
    report = _verify(grants, action_receipts=[tampered])
    assert any("does not verify" in v for v in report.violations)


def test_tool_call_without_a_name_is_a_violation_under_restricted_scope():
    _, _, worker, grants = _chain()
    receipt = _receipt(worker, "worker1", (StepType.TOOL_CALL, {"cost_usd": 1.0}))
    report = _verify(grants, action_receipts=[receipt])
    assert any("no tool_name" in v for v in report.violations)


@pytest.mark.parametrize("cost", [-50.0, float("inf"), "lots"])
def test_invalid_costs_are_violations(cost):
    _, _, worker, grants = _chain()
    receipt = _receipt(
        worker,
        "worker1",
        (StepType.TOOL_CALL, {"tool_name": "web_search", "cost_usd": 30.0}),
        (StepType.TOOL_CALL, {"tool_name": "web_search", "cost_usd": cost}),
    )
    report = _verify(grants, action_receipts=[receipt])
    assert not report.is_valid
    assert any("cost_usd" in v for v in report.violations)
