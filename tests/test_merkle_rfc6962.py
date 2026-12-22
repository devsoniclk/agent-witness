import hashlib

import pytest

from agent_witness.batch_anchor import BatchAnchorEngine
from agent_witness.log import _compute_merkle_root
from agent_witness.merkle import MerkleTree, compute_leaf_hash, verify_merkle_proof
from agent_witness.models import DeliberationStep, StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.streaming import StreamingActionSession


def _leaves(n):
    return [hashlib.sha256(bytes([i])).digest() for i in range(n)]


def _tree_from_leaves(leaves):
    tree = MerkleTree.__new__(MerkleTree)
    tree.steps = []
    tree.leaves = list(leaves)
    tree.levels = []
    tree._build_tree()
    return tree


@pytest.mark.parametrize("n", range(1, 18))
def test_root_matches_rfc6962_reference(n):
    leaves = _leaves(n)
    assert _tree_from_leaves(leaves).root == _compute_merkle_root(leaves)


@pytest.mark.parametrize("n", range(1, 18))
def test_every_proof_verifies(n):
    tree = _tree_from_leaves(_leaves(n))
    for i in range(n):
        proof = tree.generate_proof(i)
        assert verify_merkle_proof(leaf_hash=proof.leaf_hash, proof=proof, root_hash=tree.root_hex)


def test_duplicating_last_leaf_changes_root():
    a, b, c = _leaves(3)
    assert _tree_from_leaves([a, b, c]).root != _tree_from_leaves([a, b, c, c]).root


def test_streaming_root_matches_final_tree():
    session = StreamingActionSession(session_id="s", agent_id="a")
    for i in range(7):
        rec = session.append_step(StepType.THOUGHT, f"step {i}")
        tree = MerkleTree(session.steps)
        assert rec.rolling_merkle_root == tree.root_hex


def test_batch_proofs_verify_for_odd_count():
    anchor = BatchAnchorEngine(epoch_id="e1")
    receipts = []
    for i in range(5):
        engine = WitnessEngine(f"agent-{i}", "m", "p")
        engine.record_step(StepType.DECISION, f"decision {i}")
        receipts.append(engine.finalize_receipt())
        anchor.add_receipt(receipts[-1])
    _, proofs = anchor.build_batch()
    for receipt, proof in zip(receipts, proofs):
        assert BatchAnchorEngine.verify_batch_inclusion(receipt, proof)


def _step(content, metadata):
    return DeliberationStep(step_type=StepType.TOOL_CALL, index=0, content=content, metadata=metadata, timestamp=1.0)


def test_metadata_cannot_be_reshaped_without_changing_leaf():
    one_field = _step("pay", {"a": "1;b=2"})
    two_fields = _step("pay", {"a": "1", "b": "2"})
    assert compute_leaf_hash(one_field) != compute_leaf_hash(two_fields)


def test_content_cannot_absorb_metadata_without_changing_leaf():
    assert compute_leaf_hash(_step("x:k=v", {})) != compute_leaf_hash(_step("x", {"k": "v"}))
    assert compute_leaf_hash(_step("send 1", {"to": "bob"})) != compute_leaf_hash(_step("send 1", {"to": "bob "}))


def test_canonical_encoding_is_stable():
    step = _step("pay", {"b": 2, "a": "1"})
    assert step.to_canonical_bytes() == b'["agent-witness/step/v2",0,"tool_call","pay",{"a":"1","b":2},1000]'


def test_empty_action_tree_root_is_documented_value():
    # Zero step receipts are signed over this root, so it must not change.
    assert MerkleTree([]).root_hex == hashlib.sha256(b"\x00").hexdigest()
    assert _compute_merkle_root([]) == hashlib.sha256(b"").digest()
    engine = WitnessEngine(agent_id="a", model_id="m", system_prompt="p")
    receipt = engine.finalize_receipt()
    assert receipt.merkle_root == hashlib.sha256(b"\x00").hexdigest()
    assert WitnessEngine.verify_receipt(receipt)
