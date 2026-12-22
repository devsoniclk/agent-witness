import pytest

from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.rollup import RollupBatchAggregator, RollupBatchReceipt, RollupInclusionProof
from agent_witness.signer import AgentSigner


def make_receipt(agent_name: str, step_content: str):
    signer = AgentSigner()
    engine = WitnessEngine(
        agent_id=agent_name,
        signer=signer,
        model_id="gpt-4o",
        system_prompt="Test system prompt",
    )
    engine.record_step(StepType.OBSERVATION, f"Obs: {step_content}")
    engine.record_step(StepType.DECISION, f"Decision: {step_content}")
    return engine.finalize_receipt()


def test_rollup_aggregate_and_verify():
    r1 = make_receipt("agent_1", "Action A")
    r2 = make_receipt("agent_2", "Action B")
    r3 = make_receipt("agent_3", "Action C")
    r4 = make_receipt("agent_4", "Action D")

    batch, super_tree = RollupBatchAggregator.aggregate([r1, r2, r3, r4])
    assert batch.receipt_count == 4
    assert batch.total_steps == 8
    assert batch.super_merkle_root == super_tree.root_hex
    assert len(batch.participating_agents) == 4
    assert batch.calldata_compression_ratio > 1.0

    # Signature verification
    assert RollupBatchAggregator.verify_batch_receipt(batch) is True

    # Inclusion proof verification
    proof = RollupBatchAggregator.generate_inclusion_proof(batch, super_tree, r2.merkle_root)
    assert proof.receipt_merkle_root == r2.merkle_root
    assert proof.leaf_index == 1
    assert RollupBatchAggregator.verify_inclusion_proof(proof) is True


def test_rollup_invalid_inclusion_proof_fails():
    r1 = make_receipt("agent_1", "Action A")
    r2 = make_receipt("agent_2", "Action B")
    batch, super_tree = RollupBatchAggregator.aggregate([r1, r2])

    proof = RollupBatchAggregator.generate_inclusion_proof(batch, super_tree, r1.merkle_root)
    # Corrupt proof receipt root
    tampered_proof = RollupInclusionProof(
        receipt_merkle_root="0x" + "9" * 64,
        batch_id=proof.batch_id,
        super_merkle_root=proof.super_merkle_root,
        leaf_index=proof.leaf_index,
        audit_path=proof.audit_path,
    )
    assert RollupBatchAggregator.verify_inclusion_proof(tampered_proof) is False


def test_rollup_batch_receipt_rejects_altered_receipt_roots():
    signer = AgentSigner()
    r1, r2, r3 = (make_receipt(f"agent_{i}", f"Action {i}") for i in range(3))
    batch, _ = RollupBatchAggregator.aggregate([r1, r2], batch_signer=signer)
    assert RollupBatchAggregator.verify_batch_receipt(batch, signer=signer) is True

    # The signature does not cover the list, so it must be checked against the root.
    batch.receipt_merkle_roots = [r1.merkle_root, r3.merkle_root]
    assert RollupBatchAggregator.verify_batch_receipt(batch, signer=signer) is False


def test_rollup_inclusion_proof_must_belong_to_the_batch():
    r1, r2, r3, r4 = (make_receipt(f"agent_{i}", f"Action {i}") for i in range(4))
    batch_a, _ = RollupBatchAggregator.aggregate([r1, r2])
    batch_b, tree_b = RollupBatchAggregator.aggregate([r3, r4])
    proof_b = RollupBatchAggregator.generate_inclusion_proof(batch_b, tree_b, r3.merkle_root)

    assert RollupBatchAggregator.verify_inclusion_proof(proof_b, batch=batch_b) is True
    # A valid proof for another batch says nothing about batch A.
    assert RollupBatchAggregator.verify_inclusion_proof(proof_b, batch=batch_a) is False


def test_cli_rollup_verify_rejects_proof_from_another_batch(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    r1, r2, r3 = (make_receipt(f"agent_{i}", f"Action {i}") for i in range(3))
    batch_a, _ = RollupBatchAggregator.aggregate([r1])
    batch_b, tree_b = RollupBatchAggregator.aggregate([r2, r3])
    proof_b = RollupBatchAggregator.generate_inclusion_proof(batch_b, tree_b, r2.merkle_root)
    (tmp_path / "a.json").write_text(json.dumps(batch_a.to_dict()))
    (tmp_path / "proof.json").write_text(json.dumps(proof_b.to_dict()))

    res = subprocess.run(
        [sys.executable, "-m", "agent_witness.cli", "rollup", "verify",
         "--batch-file", str(tmp_path / "a.json"), "--proof-file", str(tmp_path / "proof.json"), "--json"],
        cwd=str(tmp_path), capture_output=True, text=True, check=False,
        env={"PYTHONPATH": str(Path(__file__).parent.parent)},
    )
    assert res.returncode == 1, res.stdout + res.stderr
    report = json.loads(res.stdout)
    assert report["batch_signature_valid"] is True
    assert report["inclusion_proof_valid"] is False
