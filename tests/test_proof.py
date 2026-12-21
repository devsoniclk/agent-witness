import pytest
from agent_witness.models import StepType
from agent_witness.proof import export_proof_bundle, verify_proof_bundle
from agent_witness.receipt import WitnessEngine
from agent_witness.signer import AgentSigner


def test_export_and_verify_proof_bundle():
    signer = AgentSigner()
    engine = WitnessEngine(
        agent_id="vault-agent-07",
        model_id="claude-3-7-sonnet",
        system_prompt="You manage vault deposits.",
        signer=signer,
    )

    engine.record_step(StepType.OBSERVATION, "Balance is 500,000 USDC")
    engine.record_step(StepType.THOUGHT, "Yield rate in Vault A is 14.2% APY")
    engine.record_step(StepType.TOOL_CALL, "deposit(amount=100000, vault='0x1234')")
    engine.record_step(StepType.TOOL_RESULT, "deposit_tx=0xabcdef123 status=confirmed")
    engine.record_step(StepType.DECISION, "Allocation updated successfully")

    receipt = engine.finalize_receipt()

    # Disclose only step #2 (the tool call)
    bundle = export_proof_bundle(receipt, step_index=2)

    assert bundle.agent_id == "vault-agent-07"
    assert bundle.merkle_root == receipt.merkle_root
    assert bundle.disclosed_step["index"] == 2
    assert "deposit(" in bundle.disclosed_step["content"]

    # Verify bundle standalone
    is_valid, reason = verify_proof_bundle(bundle.to_dict())
    assert is_valid, reason
    assert "Verified" in reason


def test_proof_bundle_tamper_leaf_content():
    engine = WitnessEngine(
        agent_id="test-agent",
        model_id="gpt-4o",
        system_prompt="Test system prompt",
    )
    engine.record_step(StepType.OBSERVATION, "Step 0")
    engine.record_step(StepType.DECISION, "Step 1: Authorized $100 transfer")
    receipt = engine.finalize_receipt()

    bundle = export_proof_bundle(receipt, step_index=1)
    bundle_dict = bundle.to_dict()

    # Tamper with the disclosed content
    bundle_dict["disclosed_step"]["content"] = "Step 1: Authorized $1,000,000 transfer"

    is_valid, reason = verify_proof_bundle(bundle_dict)
    assert not is_valid
    assert "Leaf hash mismatch" in reason


def test_proof_bundle_tamper_merkle_root():
    engine = WitnessEngine(
        agent_id="test-agent",
        model_id="gpt-4o",
        system_prompt="Test system prompt",
    )
    engine.record_step(StepType.OBSERVATION, "Step 0")
    engine.record_step(StepType.DECISION, "Step 1")
    receipt = engine.finalize_receipt()

    bundle = export_proof_bundle(receipt, step_index=1)
    bundle_dict = bundle.to_dict()

    # Tamper with root
    bundle_dict["merkle_root"] = "0" * 64

    is_valid, reason = verify_proof_bundle(bundle_dict)
    assert not is_valid
    assert "failed against root" in reason


def test_export_proof_out_of_bounds():
    engine = WitnessEngine("agent", "model", "prompt")
    engine.record_step(StepType.OBSERVATION, "Only step")
    receipt = engine.finalize_receipt()

    with pytest.raises(IndexError):
        export_proof_bundle(receipt, step_index=5)


def _signed_bundle(step_index=1, steps=5):
    signer = AgentSigner()
    engine = WitnessEngine("sig-agent", "model-x", "Signed prompt", signer=signer)
    for i in range(steps):
        engine.record_step(StepType.THOUGHT, f"step {i}")
    receipt = engine.finalize_receipt()
    return signer, receipt, export_proof_bundle(receipt, step_index=step_index).to_dict()


def test_proof_bundle_carries_signed_payload_fields():
    _, receipt, bundle = _signed_bundle()
    assert bundle["system_prompt_hash"] == receipt.system_prompt_hash
    assert bundle["step_count"] == receipt.step_count


def test_proof_bundle_signature_verified_when_signer_given():
    signer, _, bundle = _signed_bundle()
    is_valid, reason = verify_proof_bundle(bundle, signer=signer)
    assert is_valid, reason


def test_proof_bundle_rejects_wrong_signer():
    _, _, bundle = _signed_bundle()
    is_valid, reason = verify_proof_bundle(bundle, signer=AgentSigner())
    assert not is_valid
    assert "signature" in reason.lower()


def test_proof_bundle_verifies_with_public_key_only():
    signer, _, bundle = _signed_bundle()
    assert verify_proof_bundle(bundle, pubkey_hex=signer.pubkey_hex)[0] is True
    is_valid, reason = verify_proof_bundle(bundle, pubkey_hex=AgentSigner().pubkey_hex)
    assert not is_valid
    assert "signature" in reason.lower()


def test_self_rooted_forgery_passes_membership_but_fails_signature():
    """An attacker can build a one-step tree with any content and its own root.

    Membership alone accepts it; a caller that supplies the agent's key must not.
    """
    signer, receipt, _ = _signed_bundle()
    forger = WitnessEngine("sig-agent", "model-x", "Signed prompt", signer=AgentSigner())
    for i in range(receipt.step_count):
        forger.record_step(StepType.THOUGHT, "forged" if i == 1 else f"step {i}")
    forged = export_proof_bundle(forger.finalize_receipt(), step_index=1).to_dict()
    forged["signature"] = receipt.signature

    assert verify_proof_bundle(forged)[0] is True
    is_valid, reason = verify_proof_bundle(forged, signer=signer)
    assert not is_valid


def test_proof_bundle_signer_requires_payload_fields():
    signer, _, bundle = _signed_bundle()
    del bundle["system_prompt_hash"]
    is_valid, reason = verify_proof_bundle(bundle, signer=signer)
    assert not is_valid
    assert "system_prompt_hash" in reason


def test_proof_bundle_rejects_mismatched_leaf_index_and_path():
    _, _, bundle = _signed_bundle(step_index=2)
    bundle["merkle_proof"]["leaf_index"] = 3
    assert verify_proof_bundle(bundle)[0] is False

    _, _, bundle = _signed_bundle(step_index=2)
    bundle["merkle_proof"]["audit_path"].append({"direction": "right", "hash": "00" * 32})
    assert verify_proof_bundle(bundle)[0] is False

    _, _, bundle = _signed_bundle(step_index=2)
    first = bundle["merkle_proof"]["audit_path"][0]
    first["direction"] = "left" if first["direction"] == "right" else "right"
    assert verify_proof_bundle(bundle)[0] is False


def test_legacy_bundle_without_new_fields_still_verifies_membership():
    _, _, bundle = _signed_bundle()
    del bundle["system_prompt_hash"]
    del bundle["step_count"]
    is_valid, reason = verify_proof_bundle(bundle)
    assert is_valid, reason


def test_every_step_of_odd_sized_trees_verifies():
    """The last step of a tree whose size is not a power of two moves up
    without a sibling, so its audit path is shorter than the tree height."""
    for steps in range(1, 12):
        signer, receipt, _ = _signed_bundle(step_index=0, steps=steps)
        for idx in range(steps):
            bundle = export_proof_bundle(receipt, step_index=idx).to_dict()
            is_valid, reason = verify_proof_bundle(bundle, signer=signer)
            assert is_valid, f"step {idx} of {steps}: {reason}"


def test_promoted_step_rejects_padded_or_flipped_path():
    _, receipt, _ = _signed_bundle(step_index=0, steps=5)
    bundle = export_proof_bundle(receipt, step_index=4).to_dict()
    assert verify_proof_bundle(bundle)[0] is True

    padded = export_proof_bundle(receipt, step_index=4).to_dict()
    padded["merkle_proof"]["audit_path"].insert(0, {"direction": "right", "hash": "00" * 32})
    assert verify_proof_bundle(padded)[0] is False

    flipped = export_proof_bundle(receipt, step_index=4).to_dict()
    flipped["merkle_proof"]["audit_path"][0]["direction"] = "right"
    assert verify_proof_bundle(flipped)[0] is False


def test_audit_path_directions_match_generated_proofs():
    from agent_witness.merkle import MerkleTree, audit_path_directions

    for size in range(1, 20):
        tree = MerkleTree([f"leaf {i}".encode() for i in range(size)])
        for idx in range(size):
            path = tree.generate_proof(idx).audit_path
            assert [p["direction"] for p in path] == audit_path_directions(idx, size)
