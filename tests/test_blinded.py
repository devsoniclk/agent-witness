import pytest
from agent_witness.blinded import (
    BlindedAttestationEngine,
    BlindedReceipt,
    RangeProofCommitment,
    compute_blinded_hash,
)
from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.signer import AgentSigner


def test_blinded_commitment_lifecycle():
    val = 4250.75
    c_hash, salt = BlindedAttestationEngine.create_commitment(val)

    assert len(c_hash) == 64
    assert len(salt) == 32
    assert BlindedAttestationEngine.verify_commitment(c_hash, val, salt)
    assert not BlindedAttestationEngine.verify_commitment(c_hash, 9999.99, salt)


def test_range_proof_generation_and_verification():
    val = 250.0
    min_val = 100.0
    max_val = 500.0

    proof, salt = BlindedAttestationEngine.create_range_proof(val, min_val, max_val)
    assert proof.min_value == min_val
    assert proof.max_value == max_val
    assert len(proof.proof_token) == 64

    # Verify range proof
    assert BlindedAttestationEngine.verify_range_proof(proof)

    # Tampered bounds fail verification
    tampered_proof = RangeProofCommitment(
        commitment_hash=proof.commitment_hash,
        min_value=50.0,
        max_value=max_val,
        proof_token=proof.proof_token,
    )
    assert not BlindedAttestationEngine.verify_range_proof(tampered_proof)


def test_blind_witness_receipt():
    signer = AgentSigner()
    engine = WitnessEngine(agent_id="trading_agent", signer=signer)
    engine.record_step(StepType.THOUGHT, "Target trade size calculated")
    engine.record_step(
        StepType.DECISION,
        {
            "action": "execute_swap",
            "trade_amount_usd": 1500.0,
            "private_vault_id": "vault_secret_9988",
        },
    )
    receipt = engine.finalize()

    blinded, private_salts = BlindedAttestationEngine.blind_receipt(
        receipt=receipt,
        sensitive_keys=["trade_amount_usd", "private_vault_id"],
        range_rules={"trade_amount_usd": (500.0, 5000.0)},
    )

    assert isinstance(blinded, BlindedReceipt)
    assert blinded.original_receipt_id == receipt.receipt_id
    assert blinded.merkle_root == receipt.merkle_root
    assert len(blinded.commitments) == 2
    assert "step_1_trade_amount_usd" in blinded.commitments
    assert "step_1_private_vault_id" in blinded.commitments

    # Range proof exists for trade_amount_usd
    assert "step_1_trade_amount_usd" in blinded.range_proofs
    rp = blinded.range_proofs["step_1_trade_amount_usd"]
    assert rp.min_value == 500.0
    assert rp.max_value == 5000.0

    # Blinded receipt structure verifies
    assert BlindedAttestationEngine.verify_blinded_receipt(blinded)


def _blinded_trade_receipt():
    engine = WitnessEngine(agent_id="trading_agent", model_id="m-1", system_prompt="p", signer=AgentSigner())
    engine.record_step(StepType.THOUGHT, "Sizing the trade")
    engine.record_step(StepType.DECISION, {"action": "swap", "trade_amount_usd": 1500.0})
    receipt = engine.finalize()
    blinded, _ = BlindedAttestationEngine.blind_receipt(
        receipt, sensitive_keys=["trade_amount_usd"], range_rules={"trade_amount_usd": (500.0, 5000.0)}
    )
    return receipt, blinded


def test_blinded_receipt_carries_the_signed_fields():
    receipt, blinded = _blinded_trade_receipt()
    d = blinded.to_dict()
    assert d["model_id"] == receipt.model_id
    assert d["system_prompt_hash"] == receipt.system_prompt_hash
    assert d["step_count"] == receipt.step_count == 2


@pytest.mark.parametrize(
    "field, value",
    [
        ("signature", "00" * 64),
        ("merkle_root", "ab" * 32),
        ("model_id", "other-model"),
        ("system_prompt_hash", "cd" * 32),
        ("agent_id", "someone_else"),
        ("agent_pubkey", AgentSigner().pubkey_hex),
    ],
)
def test_blinded_receipt_verification_checks_the_signature(field, value):
    _, blinded = _blinded_trade_receipt()
    assert BlindedAttestationEngine.verify_blinded_receipt(blinded)
    setattr(blinded, field, value)
    assert not BlindedAttestationEngine.verify_blinded_receipt(blinded)


def test_blinded_receipt_with_a_dropped_step_fails():
    _, blinded = _blinded_trade_receipt()
    blinded.blinded_steps.pop()
    assert not BlindedAttestationEngine.verify_blinded_receipt(blinded)
