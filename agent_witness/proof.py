import json
from typing import Any, Dict, Optional, Tuple
from .merkle import audit_path_directions, compute_leaf_hash, verify_merkle_proof
from .models import DeliberationStep, MerkleProof, ProofBundle, StepType, WitnessReceipt
from .signer import AgentSigner


def export_proof_bundle(receipt: WitnessReceipt, step_index: int) -> ProofBundle:
    """
    Exports a standalone selective-disclosure proof bundle for a specific step index.
    The bundle contains ONLY the disclosed step, its Merkle audit path to the root,
    and the cryptographic receipt attestation metadata.
    """
    if step_index < 0 or step_index >= len(receipt.steps):
        raise IndexError(f"Step index {step_index} out of bounds (receipt has {len(receipt.steps)} steps)")

    step_dict = receipt.steps[step_index]

    # Reconstruct the tree from receipt steps to generate the Merkle proof
    from .merkle import MerkleTree

    steps = [
        DeliberationStep(
            step_type=StepType(s["type"]),
            index=s["index"],
            content=s["content"],
            metadata=s.get("metadata", {}),
            timestamp=s.get("timestamp", 0.0),
        )
        for s in receipt.steps
    ]
    tree = MerkleTree(steps)
    merkle_proof = tree.generate_proof(step_index)

    return ProofBundle(
        version="1.0.0",
        agent_id=receipt.agent_id,
        agent_pubkey=receipt.agent_pubkey,
        model_id=receipt.model_id,
        merkle_root=receipt.merkle_root,
        signature=receipt.signature,
        disclosed_step=step_dict,
        merkle_proof=merkle_proof,
        system_prompt_hash=receipt.system_prompt_hash,
        step_count=receipt.step_count,
    )


def verify_proof_bundle(
    bundle_data: Dict[str, Any],
    signer: Optional[AgentSigner] = None,
    pubkey_hex: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Verifies a standalone ProofBundle:
    1. Reconstructs canonical leaf hash for the disclosed step using RFC 6962 0x00 prefix.
    2. Validates that the reconstructed leaf hash matches disclosed_step['leaf_hash'].
    3. Checks that the proof's leaf_index and audit path directions match the
       disclosed step's position (and the tree shape, when step_count is present).
    4. Verifies the Merkle inclusion proof against merkle_root using RFC 6962 0x01 prefixes.
    5. If a signer or ``pubkey_hex`` is provided, verifies the agent signature
       over the attested root with that key. Without either, only Merkle
       membership is checked: anyone can build a bundle that passes against a
       root they chose themselves.

    Returns:
        (is_valid, reason)
    """
    disclosed = bundle_data.get("disclosed_step")
    if not disclosed:
        return False, "Missing disclosed_step in bundle"

    merkle_root = bundle_data.get("merkle_root")
    if not merkle_root:
        return False, "Missing merkle_root in bundle"

    proof_dict = bundle_data.get("merkle_proof")
    if not proof_dict:
        return False, "Missing merkle_proof in bundle"

    # 1. Reconstruct DeliberationStep
    try:
        step = DeliberationStep(
            step_type=StepType(disclosed["type"]),
            index=disclosed["index"],
            content=disclosed["content"],
            metadata=disclosed.get("metadata", {}),
            timestamp=disclosed.get("timestamp", 0.0),
        )
    except Exception as e:
        return False, f"Invalid disclosed step structure: {e}"

    # 2. Check leaf hash
    expected_leaf_hash = compute_leaf_hash(step).hex()
    recorded_leaf_hash = disclosed.get("leaf_hash")
    if expected_leaf_hash != recorded_leaf_hash:
        return False, f"Leaf hash mismatch: recomputed {expected_leaf_hash} != {recorded_leaf_hash}"

    # 3. Check Merkle inclusion proof
    try:
        merkle_proof = MerkleProof(
            leaf_index=proof_dict["leaf_index"],
            leaf_hash=proof_dict["leaf_hash"],
            audit_path=proof_dict["audit_path"],
        )
    except Exception as e:
        return False, f"Invalid Merkle proof structure: {e}"

    if merkle_proof.leaf_hash != recorded_leaf_hash:
        return False, "Merkle proof leaf_hash does not match disclosed step leaf_hash"

    # Bind the audit path to the disclosed position so a valid path cannot be
    # replayed for a step claiming a different index.
    if merkle_proof.leaf_index != step.index:
        return False, f"Merkle proof leaf_index {merkle_proof.leaf_index} != disclosed step index {step.index}"

    step_count = bundle_data.get("step_count") or 0
    if step_count:
        if not 0 <= step.index < step_count:
            return False, f"Disclosed step index {step.index} out of range for step_count {step_count}"
        # The last step of a tree whose size is not a power of two has no
        # sibling on some levels, so its path is shorter than the tree height.
        expected_directions = audit_path_directions(step.index, step_count)
        if len(merkle_proof.audit_path) != len(expected_directions):
            return False, (
                f"Audit path length {len(merkle_proof.audit_path)} != {len(expected_directions)} "
                f"expected for step {step.index} of {step_count}"
            )
    else:
        idx = merkle_proof.leaf_index
        expected_directions = []
        for _ in merkle_proof.audit_path:
            expected_directions.append("left" if idx & 1 else "right")
            idx >>= 1

    for node, expected_direction in zip(merkle_proof.audit_path, expected_directions):
        if node.get("direction") != expected_direction:
            return False, "Audit path directions do not match the disclosed step index"

    is_member = verify_merkle_proof(recorded_leaf_hash, merkle_proof, merkle_root)
    if not is_member:
        return False, f"Merkle inclusion proof verification failed against root {merkle_root}"

    # 5. Signature verification over the attested root
    if signer is not None or pubkey_hex is not None:
        prompt_hash = bundle_data.get("system_prompt_hash")
        if not prompt_hash or not step_count:
            return False, "Bundle lacks system_prompt_hash/step_count needed to verify the signature"
        payload = (
            f"{bundle_data.get('agent_id', '')}:{bundle_data.get('model_id', '')}:"
            f"{prompt_hash}:{merkle_root}:{step_count}"
        ).encode("utf-8")
        signature = bundle_data.get("signature", "")
        if signer is not None:
            sig_ok = signer.verify(payload, signature)
        else:
            sig_ok = AgentSigner.verify_with_pubkey(str(pubkey_hex), payload, signature)
        if not sig_ok:
            return False, "Agent signature over the Merkle root is invalid"

    return True, f"Verified: Step #{step.index} is cryptographically bound to Merkle root {merkle_root}"


def check_proof_bundle(
    bundle_data: Dict[str, Any],
    trusted_pubkeys: Optional[Dict[str, str]] = None,
) -> Tuple[bool, str, Optional[str]]:
    """
    Verifies a proof bundle including its agent signature, the way the
    ``verify-proof`` command and the ``witness_verify_proof`` MCP tool do.

    With ``trusted_pubkeys`` (agent ID to public key hex) the bundle must be
    signed with the key listed for its agent. Without it the signature is
    checked against the key the bundle names. Legacy bundles that lack
    ``system_prompt_hash``/``step_count`` can only be checked for Merkle
    membership.

    Returns:
        (is_valid, reason, note) where ``note`` says what was not checked.
    """
    agent_id = bundle_data.get("agent_id", "")
    signed_fields = bool(bundle_data.get("system_prompt_hash") and bundle_data.get("step_count"))
    if trusted_pubkeys is not None:
        pinned = trusted_pubkeys.get(agent_id)
        if not pinned:
            return False, f"Agent {agent_id!r} is not in the trusted key set.", None
        if bundle_data.get("agent_pubkey") and bundle_data["agent_pubkey"].lower() != pinned.lower():
            return False, f"Bundle names a different key than the trusted key for {agent_id!r}.", None
        is_valid, reason = verify_proof_bundle(bundle_data, pubkey_hex=pinned)
        return is_valid, reason, None
    if signed_fields:
        # Check the signature at least against the key the bundle names, so
        # a bundle with an altered root or a copied signature is rejected.
        is_valid, reason = verify_proof_bundle(bundle_data, pubkey_hex=bundle_data.get("agent_pubkey", ""))
        return is_valid, reason, (
            "signed with the key named in the bundle itself. "
            "Pin the agent's key (--trusted-keys, or trusted_pubkeys over MCP) to check it."
        )
    is_valid, reason = verify_proof_bundle(bundle_data)
    return is_valid, reason, (
        "legacy bundle without system_prompt_hash/step_count; "
        "only Merkle membership was checked, not the signature."
    )
