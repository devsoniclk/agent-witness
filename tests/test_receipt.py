import pytest

from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.signer import AgentSigner


def test_witness_engine_lifecycle():
    signer = AgentSigner()
    engine = WitnessEngine(
        agent_id="agent-trader-01",
        model_id="claude-3-7-sonnet",
        system_prompt="You are an autonomous treasury execution bot.",
        signer=signer,
    )

    engine.record_step(StepType.OBSERVATION, "Gas price is 15 Gwei")
    engine.record_step(StepType.THOUGHT, "Gas is within target threshold; proceeding")
    engine.record_step(StepType.DECISION, "Execute rebalance transaction", metadata={"amount_usdc": 5000})

    receipt = engine.finalize_receipt()

    assert receipt.agent_id == "agent-trader-01"
    assert receipt.step_count == 3
    assert len(receipt.merkle_root) == 64
    assert len(receipt.signature) == 128

    # Verify receipt authenticity
    assert WitnessEngine.verify_receipt(receipt, signer)


def test_witness_engine_tamper_signature_fails():
    signer = AgentSigner()
    engine = WitnessEngine(
        agent_id="agent-trader-01",
        model_id="claude-3-7-sonnet",
        system_prompt="Standard system prompt",
        signer=signer,
    )
    engine.record_step(StepType.DECISION, "Send 100 USDC")
    receipt = engine.finalize_receipt()

    # Tamper with an internal step
    receipt.steps[0]["content"] = "Send 1,000,000 USDC"

    # Re-verification must fail because reconstructed Merkle root won't match signature
    assert not WitnessEngine.verify_receipt(receipt, signer)


def test_metadata_with_mixed_key_types_finalizes_and_survives_json():
    import json as _json
    from agent_witness.models import WitnessReceipt as _Receipt

    engine = WitnessEngine(agent_id="a", model_id="m", system_prompt="p")
    engine.record_step(StepType.TOOL_CALL, "call", metadata={1: "a", "b": 2})
    engine.record_step(StepType.TOOL_RESULT, {"rows": {2: "x", 10: "y"}})
    receipt = engine.finalize_receipt()

    stored = _Receipt.from_dict(_json.loads(_json.dumps(receipt.to_dict())))
    assert WitnessEngine.verify_receipt(stored)


def test_int_keyed_metadata_verifies_after_saving():
    import json as _json
    from agent_witness.models import WitnessReceipt as _Receipt

    engine = WitnessEngine(agent_id="a", model_id="m", system_prompt="p")
    engine.record_step(StepType.TOOL_CALL, "call", metadata={2: "a", 10: "b"})
    receipt = engine.finalize_receipt()
    stored = _Receipt.from_dict(_json.loads(_json.dumps(receipt.to_dict())))
    assert WitnessEngine.verify_receipt(stored)


def test_metadata_keys_colliding_as_strings_are_rejected():
    engine = WitnessEngine(agent_id="a", model_id="m", system_prompt="p")
    with pytest.raises(ValueError):
        engine.record_step(StepType.TOOL_CALL, "call", metadata={1: "a", "1": "b"})
