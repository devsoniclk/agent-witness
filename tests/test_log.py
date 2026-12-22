from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from agent_witness.log import TransparencyLog
from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.signer import AgentSigner


def _create_dummy_receipt(agent_id: str, action: str):
    engine = WitnessEngine(
        agent_id=agent_id,
        model_id="gpt-4o",
        system_prompt="Test transparency log",
    )
    engine.record_step(StepType.OBSERVATION, f"Observed market condition for {action}")
    engine.record_step(StepType.DECISION, f"Execute {action}")
    return engine.finalize_receipt()


def test_transparency_log_append_and_root():
    log = TransparencyLog()
    assert log.tree_size == 0

    r1 = _create_dummy_receipt("agent-01", "trade_1")
    rec1 = log.append_receipt(r1)

    assert log.tree_size == 1
    assert rec1.log_index == 0
    assert len(log.get_root()) == 64

    r2 = _create_dummy_receipt("agent-02", "trade_2")
    rec2 = log.append_receipt(r2)

    assert log.tree_size == 2
    assert rec2.log_index == 1
    assert log.get_root(1) != log.get_root(2)


def test_transparency_log_inclusion_proof():
    log = TransparencyLog()
    receipts = [_create_dummy_receipt(f"agent-{i}", f"action_{i}") for i in range(5)]
    for r in receipts:
        log.append_receipt(r)

    assert log.tree_size == 5
    current_root = log.get_root()

    for idx in range(5):
        proof = log.get_inclusion_proof(idx)
        assert proof.log_index == idx
        assert proof.log_root == current_root
        assert TransparencyLog.verify_inclusion_proof(proof) is True

    # Tampered inclusion proof must fail
    proof_0 = log.get_inclusion_proof(0)
    proof_0.entry_hash = "deadbeef" * 8
    assert TransparencyLog.verify_inclusion_proof(proof_0) is False


def test_transparency_log_consistency_proof():
    log = TransparencyLog()
    for i in range(8):
        log.append_receipt(_create_dummy_receipt(f"agent-{i}", f"action_{i}"))

    # Consistency between size 3 and size 8
    proof = log.get_consistency_proof(old_size=3, new_size=8)
    assert proof.old_size == 3
    assert proof.new_size == 8
    # RFC 6962 PROOF(3, D[8]) = [leaf2, leaf3, MTH(D[0:2]), MTH(D[4:8])]
    assert len(proof.proof_hashes) == 4

    valid, reason = TransparencyLog.verify_consistency_proof(proof)
    assert valid is True
    assert "Verified append-only consistency" in reason

    # Inconsistent sizes
    proof.old_size = 9
    valid, reason = TransparencyLog.verify_consistency_proof(proof)
    assert valid is False


def test_transparency_log_checkpoint_signing_and_verification():
    signer = AgentSigner()
    log = TransparencyLog(signer=signer)

    for i in range(3):
        log.append_receipt(_create_dummy_receipt(f"agent-{i}", f"action_{i}"))

    cp = log.create_checkpoint()
    assert cp.tree_size == 3
    assert cp.signer_pubkey == signer.pubkey_hex
    assert TransparencyLog.verify_checkpoint(cp, signer) is True

    # Tampered checkpoint must fail
    cp.log_root = "0" * 64
    assert TransparencyLog.verify_checkpoint(cp, signer) is False


def test_transparency_log_disk_persistence():
    with tempfile.TemporaryDirectory() as td:
        log_dir = Path(td)
        log1 = TransparencyLog(log_dir=log_dir)

        r1 = _create_dummy_receipt("agent-p1", "persist_1")
        r2 = _create_dummy_receipt("agent-p2", "persist_2")
        log1.append_receipt(r1)
        log1.append_receipt(r2)
        root1 = log1.get_root()

        # Reopen log in fresh instance
        log2 = TransparencyLog(log_dir=log_dir)
        assert log2.tree_size == 2
        assert log2.get_root() == root1
        assert log2.entries[0].receipt_id == f"agent-p1:{r1.merkle_root[:16]}"


def _log_with(n: int) -> TransparencyLog:
    log = TransparencyLog()
    for i in range(n):
        log.append_receipt(_create_dummy_receipt(f"agent-{i}", f"action_{i}"))
    return log


def test_consistency_proofs_verify_for_every_size_pair():
    log = _log_with(17)
    for new in range(0, 18):
        for old in range(0, new + 1):
            proof = log.get_consistency_proof(old, new)
            valid, reason = TransparencyLog.verify_consistency_proof(proof)
            assert valid, (old, new, reason)


def test_consistency_proof_rejects_forged_roots():
    from agent_witness.models import ConsistencyProof

    forged = ConsistencyProof(
        old_size=3, new_size=8, old_root="aa" * 32, new_root="bb" * 32, proof_hashes=["cc" * 32] * 5
    )
    valid, _ = TransparencyLog.verify_consistency_proof(forged)
    assert valid is False

    log = _log_with(8)
    proof = log.get_consistency_proof(3, 8)
    proof.new_root = "00" * 32
    assert TransparencyLog.verify_consistency_proof(proof)[0] is False

    proof = log.get_consistency_proof(3, 8)
    proof.old_root = "00" * 32
    assert TransparencyLog.verify_consistency_proof(proof)[0] is False


def test_consistency_proof_rejects_tampered_or_truncated_path():
    log = _log_with(13)
    for old in range(1, 13):
        proof = log.get_consistency_proof(old, 13)
        for i in range(len(proof.proof_hashes)):
            tampered = log.get_consistency_proof(old, 13)
            tampered.proof_hashes[i] = "11" * 32
            assert TransparencyLog.verify_consistency_proof(tampered)[0] is False, (old, i)
        truncated = log.get_consistency_proof(old, 13)
        truncated.proof_hashes = truncated.proof_hashes[:-1]
        assert TransparencyLog.verify_consistency_proof(truncated)[0] is False, old


def test_consistency_proof_detects_rewritten_history():
    honest = _log_with(6)
    old_root = honest.get_root(3)

    forked = TransparencyLog()
    forked.append_receipt(_create_dummy_receipt("agent-0", "action_0"))
    forked.append_receipt(_create_dummy_receipt("agent-1", "action_1"))
    forked.append_receipt(_create_dummy_receipt("attacker", "rewritten"))
    for i in range(3, 6):
        forked.append_receipt(_create_dummy_receipt(f"agent-{i}", f"action_{i}"))

    proof = forked.get_consistency_proof(3, 6)
    proof.old_root = old_root
    assert TransparencyLog.verify_consistency_proof(proof)[0] is False


def test_inclusion_proofs_verify_at_every_size_and_bind_position():
    log = _log_with(11)
    for size in range(1, 12):
        for idx in range(size):
            proof = log.get_inclusion_proof(idx, tree_size=size)
            assert proof.log_root == log.get_root(size)
            assert TransparencyLog.verify_inclusion_proof(proof) is True, (idx, size)

    proof = log.get_inclusion_proof(2, tree_size=11)
    proof.log_index = 3
    assert TransparencyLog.verify_inclusion_proof(proof) is False
    proof = log.get_inclusion_proof(10, tree_size=11)
    proof.tree_size = 16
    assert TransparencyLog.verify_inclusion_proof(proof) is False


def test_empty_log_root_is_rfc6962_empty_hash():
    import hashlib

    assert TransparencyLog().get_root() == hashlib.sha256(b"").hexdigest()


def test_inclusion_proof_rejects_tree_size_beyond_the_log():
    log = TransparencyLog()
    for i in range(3):
        log.append_receipt(_create_dummy_receipt(f"agent-{i}", f"action_{i}"))

    with pytest.raises(ValueError, match="Invalid tree_size 5"):
        log.get_inclusion_proof(0, tree_size=5)
    with pytest.raises(ValueError, match="Invalid tree_size -1"):
        log.get_inclusion_proof(0, tree_size=-1)

    # Sizes up to the current size still produce verifiable proofs.
    for size in range(1, 4):
        proof = log.get_inclusion_proof(0, tree_size=size)
        assert proof.log_root == log.get_root(size)
        assert TransparencyLog.verify_inclusion_proof(proof) is True
