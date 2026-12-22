import pytest
from agent_witness.delegation import create_delegation_grant
from agent_witness.dispute import (
    ArbitrationEngine,
    DisputeClaim,
    DisputeResolutionReport,
    DisputeType,
)
from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.signer import AgentSigner


def test_dispute_unauthorized_tool_fault():
    root_signer = AgentSigner()
    agent_signer = AgentSigner()

    grant = create_delegation_grant(
        parent_signer=root_signer,
        parent_agent_id="root",
        child_agent_id="agent_trader",
        child_pubkey=agent_signer.pubkey_hex,
        scope=["market_check", "get_balance"],
    )

    # Rogue agent calls forbidden tool "transfer_funds"
    engine = WitnessEngine(agent_id="agent_trader", signer=agent_signer)
    engine.record_step(StepType.THOUGHT, "Transferring funds")
    engine.record_step(StepType.TOOL_CALL, {"tool_name": "transfer_funds"})
    receipt = engine.finalize()

    claim = DisputeClaim(
        claim_id="disp_001",
        challenger_id="auditor_node",
        target_agent_id="agent_trader",
        receipt=receipt,
        dispute_type=DisputeType.UNAUTHORIZED_TOOL,
    )

    report = ArbitrationEngine.arbitrate(claim, delegation_grant=grant)

    assert report.is_fault_confirmed is True
    assert report.verdict == "FAULT_CONFIRMED"
    assert report.faulty_agent_id == "agent_trader"
    assert report.slashing_penalty_bps == 2500
    assert "transfer_funds" in report.reason
    assert report.slashing_payload is not None
    assert report.slashing_payload.evm_calldata.startswith("0x82a5c43d")


def test_dispute_tampered_merkle_root():
    signer = AgentSigner()
    engine = WitnessEngine(agent_id="agent_x", signer=signer)
    engine.record_step(StepType.THOUGHT, "Valid thought")
    receipt = engine.finalize()

    # Artificially tamper with the declared Merkle root
    receipt.merkle_root = "0" * 64

    claim = DisputeClaim(
        claim_id="disp_tamper_001",
        challenger_id="security_oracle",
        target_agent_id="agent_x",
        receipt=receipt,
        dispute_type=DisputeType.TAMPERED_RECEIPT,
    )

    report = ArbitrationEngine.arbitrate(claim)
    assert report.is_fault_confirmed is True
    assert report.verdict == "FAULT_CONFIRMED"
    assert report.slashing_penalty_bps == 10000  # 100% slashing for tampered root


def test_dispute_dismissed_when_compliant():
    root_signer = AgentSigner()
    agent_signer = AgentSigner()

    grant = create_delegation_grant(
        parent_signer=root_signer,
        parent_agent_id="root",
        child_agent_id="agent_compliant",
        child_pubkey=agent_signer.pubkey_hex,
        scope=["market_check"],
    )

    engine = WitnessEngine(agent_id="agent_compliant", signer=agent_signer)
    engine.record_step(StepType.THOUGHT, "Checking market")
    engine.record_step(StepType.TOOL_CALL, {"tool_name": "market_check"})
    receipt = engine.finalize()

    claim = DisputeClaim(
        claim_id="disp_false_001",
        challenger_id="rival_agent",
        target_agent_id="agent_compliant",
        receipt=receipt,
        dispute_type=DisputeType.UNAUTHORIZED_TOOL,
    )

    report = ArbitrationEngine.arbitrate(claim, delegation_grant=grant)
    assert report.is_fault_confirmed is False
    assert report.verdict == "DISPUTE_DISMISSED"
    assert report.slashing_payload is None


def _dispute_receipt(agent_signer, *steps):
    engine = WitnessEngine(agent_id="agent_w", signer=agent_signer)
    for step_type, content in steps:
        engine.record_step(step_type, content)
    return engine.finalize()


def _claim(receipt, dispute_type):
    return DisputeClaim(
        claim_id="disp_dict_steps",
        challenger_id="auditor",
        target_agent_id="agent_w",
        receipt=receipt,
        dispute_type=dispute_type,
    )


def test_dispute_budget_exceeded_reads_cost_from_receipt_steps():
    root_signer, agent_signer = AgentSigner(), AgentSigner()
    grant = create_delegation_grant(
        parent_signer=root_signer,
        parent_agent_id="root",
        child_agent_id="agent_w",
        child_pubkey=agent_signer.pubkey_hex,
        scope=["api_call"],
        max_budget_usd=10.0,
    )
    over = _dispute_receipt(
        agent_signer,
        (StepType.TOOL_CALL, {"tool_name": "api_call", "cost_usd": 6.0}),
        (StepType.TOOL_CALL, {"tool_name": "api_call", "cost_usd": 6.5}),
    )
    report = ArbitrationEngine.arbitrate(_claim(over, DisputeType.BUDGET_EXCEEDED), delegation_grant=grant)
    assert report.verdict == "FAULT_CONFIRMED"
    assert "$12.50" in report.reason

    within = _dispute_receipt(agent_signer, (StepType.TOOL_CALL, {"tool_name": "api_call", "cost_usd": 4.0}))
    report = ArbitrationEngine.arbitrate(_claim(within, DisputeType.BUDGET_EXCEEDED), delegation_grant=grant)
    assert report.verdict == "DISPUTE_DISMISSED"


def test_dispute_expired_delegation_reads_step_timestamps():
    root_signer, agent_signer = AgentSigner(), AgentSigner()
    grant = create_delegation_grant(
        parent_signer=root_signer,
        parent_agent_id="root",
        child_agent_id="agent_w",
        child_pubkey=agent_signer.pubkey_hex,
        scope=["*"],
        expires_in_seconds=-60.0,
    )
    receipt = _dispute_receipt(agent_signer, (StepType.THOUGHT, "acting after expiry"))
    report = ArbitrationEngine.arbitrate(_claim(receipt, DisputeType.EXPIRED_DELEGATION), delegation_grant=grant)
    assert report.verdict == "FAULT_CONFIRMED"
    assert report.slashing_penalty_bps == 1000


def test_dispute_policy_violation_uses_policy_report_verdict():
    from agent_witness.policy import MaxStepsRule, PolicyGuard

    receipt = _dispute_receipt(
        AgentSigner(),
        (StepType.THOUGHT, "one"),
        (StepType.THOUGHT, "two"),
    )
    claim = _claim(receipt, DisputeType.POLICY_VIOLATION)

    report = ArbitrationEngine.arbitrate(claim, policy_guard=PolicyGuard([MaxStepsRule(max_steps=1)]))
    assert report.verdict == "FAULT_CONFIRMED"
    assert "MAX_STEPS_LIMIT" in report.reason

    report = ArbitrationEngine.arbitrate(claim, policy_guard=PolicyGuard([MaxStepsRule(max_steps=5)]))
    assert report.verdict == "DISPUTE_DISMISSED"
