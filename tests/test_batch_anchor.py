import json
import pytest
from agent_witness.batch_anchor import BatchAnchorEngine, BatchInclusionProof, EpochBatchReceipt
from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.signer import AgentSigner


def test_batch_anchor_engine_lifecycle():
    signer = AgentSigner()
    engine = BatchAnchorEngine(epoch_id="epoch_test_100", signer=signer)

    # Create 3 receipts
    receipts = []
    for i in range(3):
        w_engine = WitnessEngine(f"agent-{i}", "model-1", f"Prompt {i}")
        w_engine.record_step(StepType.OBSERVATION, f"Step observation {i}")
        w_engine.record_step(StepType.DECISION, f"Step decision {i}")
        rec = w_engine.finalize_receipt()
        receipts.append(rec)
        engine.add_receipt(rec)

    assert len(engine.receipts) == 3

    batch_receipt, proofs = engine.build_batch()

    assert isinstance(batch_receipt, EpochBatchReceipt)
    assert batch_receipt.epoch_id == "epoch_test_100"
    assert batch_receipt.receipt_count == 3
    assert len(batch_receipt.epoch_root) == 64
    assert len(proofs) == 3

    # Check EVM calldata & Solana memo
    evm_calldata = batch_receipt.to_evm_calldata()
    assert evm_calldata.startswith("0x94a17ec4")
    assert batch_receipt.epoch_root in evm_calldata

    solana_memo = batch_receipt.to_solana_memo()
    assert solana_memo.startswith("AW:EPOCH:epoch_test_100:")

    # Verify batch inclusion proofs
    for i, proof in enumerate(proofs):
        assert isinstance(proof, BatchInclusionProof)
        assert proof.epoch_root == batch_receipt.epoch_root
        assert proof.receipt_index == i
        is_included = BatchAnchorEngine.verify_batch_inclusion(receipts[i], proof)
        assert is_included is True

    # Tampered receipt inclusion fails
    tampered_rec = receipts[0].to_dict()
    tampered_rec["merkle_root"] = "f" * 64
    assert BatchAnchorEngine.verify_batch_inclusion(tampered_rec, proofs[0]) is False


def test_evm_calldata_uses_the_real_function_selector():
    """The selector must be the first 4 bytes of keccak256 of the signature,
    or a contract implementing recordEpochRoot rejects the call."""
    from agent_witness.eip712 import keccak256

    engine = BatchAnchorEngine(epoch_id="epoch_selector")
    engine.add_receipt({"merkle_root": "ab" * 32, "agent_id": "a", "step_count": 1, "timestamp": 1.0})
    batch_receipt, _ = engine.build_batch()
    calldata = batch_receipt.to_evm_calldata()

    expected = keccak256(b"recordEpochRoot(bytes32,uint32,uint64)")[:4].hex()
    assert expected == "94a17ec4"
    assert calldata[:10] == "0x" + expected
    assert len(calldata) == 2 + 8 + 3 * 64


def _receipt_dict(i):
    return {"merkle_root": f"{i:02x}" * 32, "agent_id": f"agent-{i}", "step_count": 1, "timestamp": 1.0}


def test_batch_inclusion_checks_the_expected_epoch_root():
    engine = BatchAnchorEngine(epoch_id="epoch_a")
    receipts = [_receipt_dict(i) for i in range(3)]
    for r in receipts:
        engine.add_receipt(r)
    batch, proofs = engine.build_batch()

    for r, proof in zip(receipts, proofs):
        assert BatchAnchorEngine.verify_batch_inclusion(r, proof, epoch_root=batch.epoch_root)
        assert BatchAnchorEngine.verify_batch_inclusion(r, proof, epoch_root="0x" + batch.epoch_root.upper())

    # A proof from another batch carries that batch's root.
    other = BatchAnchorEngine(epoch_id="epoch_b")
    outsider = _receipt_dict(9)
    other.add_receipt(outsider)
    other.add_receipt(_receipt_dict(8))
    _, other_proofs = other.build_batch()
    assert BatchAnchorEngine.verify_batch_inclusion(outsider, other_proofs[0])
    assert not BatchAnchorEngine.verify_batch_inclusion(outsider, other_proofs[0], epoch_root=batch.epoch_root)

    # So does a proof that simply names the receipt's own leaf as the root.
    forged = BatchInclusionProof(
        epoch_id="epoch_a",
        epoch_root=BatchAnchorEngine._compute_receipt_leaf(outsider).hex(),
        receipt_merkle_root=outsider["merkle_root"],
        receipt_index=0,
        total_receipts=1,
        audit_path=[],
        timestamp=0.0,
    )
    assert not BatchAnchorEngine.verify_batch_inclusion(outsider, forged, epoch_root=batch.epoch_root)


def test_batch_inclusion_checks_the_position_the_proof_claims():
    for size in range(1, 10):
        engine = BatchAnchorEngine(epoch_id="epoch_pos")
        receipts = [_receipt_dict(i) for i in range(size)]
        for r in receipts:
            engine.add_receipt(r)
        batch, proofs = engine.build_batch()
        for r, proof in zip(receipts, proofs):
            assert BatchAnchorEngine.verify_batch_inclusion(r, proof, epoch_root=batch.epoch_root)

    engine = BatchAnchorEngine(epoch_id="epoch_pos")
    receipts = [_receipt_dict(i) for i in range(5)]
    for r in receipts:
        engine.add_receipt(r)
    batch, proofs = engine.build_batch()
    genuine = proofs[2].to_dict()

    def check(**changes):
        return BatchAnchorEngine.verify_batch_inclusion(
            receipts[2], {**genuine, **changes}, epoch_root=batch.epoch_root
        )

    assert check()
    # The path still leads to the anchored root, but the proof misstates
    # where the receipt sits or how many receipts the batch holds.
    assert not check(receipt_index=0)
    assert not check(receipt_index=4)
    assert not check(receipt_index=7)
    assert not check(total_receipts=1)
    assert not check(total_receipts=100)
    # It also names a different receipt than the one being checked.
    assert not check(receipt_merkle_root="ff" * 32)
    # Directions other than the ones the position implies are refused.
    assert not check(audit_path=[{**n, "direction": "up"} if n["direction"] == "right" else n for n in genuine["audit_path"]])


@pytest.mark.parametrize(
    "changes",
    [
        {"audit_path": [{"direction": "right", "hash": "zz"}] * 3},
        {"audit_path": [{"direction": "right"}] * 3},
        {"audit_path": ["right"] * 3},
        {"audit_path": None},
        {"audit_path": 5},
        {"receipt_index": "2"},
        {"total_receipts": None},
    ],
)
def test_malformed_batch_inclusion_proof_returns_false(changes):
    engine = BatchAnchorEngine(epoch_id="epoch_bad")
    receipts = [_receipt_dict(i) for i in range(5)]
    for r in receipts:
        engine.add_receipt(r)
    batch, proofs = engine.build_batch()
    proof = {**proofs[2].to_dict(), **changes}
    assert BatchAnchorEngine.verify_batch_inclusion(receipts[2], proof) is False
    assert BatchAnchorEngine.verify_batch_inclusion(receipts[2], proof, epoch_root=batch.epoch_root) is False
