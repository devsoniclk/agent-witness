from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .models import ConsistencyProof, LogCheckpoint, LogInclusionProof, LogRecord, WitnessReceipt
from .signer import AgentSigner


def _compute_leaf_hash(data: bytes) -> bytes:
    """Computes RFC 6962 leaf hash with 0x00 prefix."""
    h = hashlib.sha256()
    h.update(b"\x00")
    h.update(data)
    return h.digest()


def _compute_parent_hash(left: bytes, right: bytes) -> bytes:
    """Computes RFC 6962 parent node hash with 0x01 prefix."""
    h = hashlib.sha256()
    h.update(b"\x01")
    h.update(left)
    h.update(right)
    return h.digest()


# RFC 6962 Merkle Tree Hash of the empty tree: SHA-256 of the empty string.
_EMPTY_TREE_HASH = hashlib.sha256(b"").digest()


def _split_point(n: int) -> int:
    """Largest power of two strictly smaller than n (RFC 6962 section 2.1), for n >= 2."""
    return 1 << ((n - 1).bit_length() - 1)


def _compute_merkle_root(leaf_hashes: List[bytes]) -> bytes:
    """RFC 6962 Merkle Tree Hash (MTH) over already-hashed leaves.

    Unlike a duplicate-last-node tree, every tree of size m is a structural prefix
    of every larger tree, which is what makes consistency proofs possible.
    """
    n = len(leaf_hashes)
    if n == 0:
        return _EMPTY_TREE_HASH
    if n == 1:
        return leaf_hashes[0]
    k = _split_point(n)
    return _compute_parent_hash(_compute_merkle_root(leaf_hashes[:k]), _compute_merkle_root(leaf_hashes[k:]))


def _inclusion_path(m: int, leaf_hashes: List[bytes]) -> List[Dict[str, str]]:
    """RFC 6962 PATH(m, D[n]), ordered from the leaf up to the root."""
    n = len(leaf_hashes)
    if n <= 1:
        return []
    k = _split_point(n)
    if m < k:
        return _inclusion_path(m, leaf_hashes[:k]) + [
            {"direction": "right", "hash": _compute_merkle_root(leaf_hashes[k:]).hex()}
        ]
    return _inclusion_path(m - k, leaf_hashes[k:]) + [
        {"direction": "left", "hash": _compute_merkle_root(leaf_hashes[:k]).hex()}
    ]


def _consistency_subproof(m: int, leaf_hashes: List[bytes], complete: bool) -> List[bytes]:
    """RFC 6962 SUBPROOF(m, D[n], b)."""
    n = len(leaf_hashes)
    if m == n:
        return [] if complete else [_compute_merkle_root(leaf_hashes)]
    k = _split_point(n)
    if m <= k:
        return _consistency_subproof(m, leaf_hashes[:k], complete) + [_compute_merkle_root(leaf_hashes[k:])]
    return _consistency_subproof(m - k, leaf_hashes[k:], False) + [_compute_merkle_root(leaf_hashes[:k])]


class TransparencyLog:
    """
    Tamper-evident, append-only chronological Transparency Log for AI agent receipts.
    Maintains a cryptographic ledger of witness receipts, publishes signed checkpoints,
    and produces verifiable audit inclusion and consistency proofs.
    """

    def __init__(
        self,
        log_dir: Optional[str | Path] = None,
        signer: Optional[AgentSigner] = None,
    ):
        self.log_dir = Path(log_dir) if log_dir else None
        self.signer = signer or AgentSigner()
        self.entries: List[LogRecord] = []
        self._leaf_hashes: List[bytes] = []

        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._load_from_disk()

    @property
    def tree_size(self) -> int:
        return len(self.entries)

    def _canonical_bytes(self, index: int, receipt: WitnessReceipt) -> bytes:
        payload = f"{index}:{receipt.agent_id}:{receipt.merkle_root}:{receipt.step_count}:{int(receipt.timestamp)}:{receipt.signature}"
        return payload.encode("utf-8")

    def _load_from_disk(self) -> None:
        if not self.log_dir:
            return
        entries_file = self.log_dir / "entries.jsonl"
        if not entries_file.exists():
            return
        with open(entries_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                rec = LogRecord(**d)
                self.entries.append(rec)
                self._leaf_hashes.append(bytes.fromhex(rec.entry_hash))

    def append_receipt(self, receipt: WitnessReceipt) -> LogRecord:
        """Appends a witness receipt to the chronological transparency log."""
        index = len(self.entries)
        receipt_id = f"{receipt.agent_id}:{receipt.merkle_root[:16]}"
        canon = self._canonical_bytes(index, receipt)
        entry_hash = _compute_leaf_hash(canon).hex()

        record = LogRecord(
            log_index=index,
            receipt_id=receipt_id,
            agent_id=receipt.agent_id,
            agent_pubkey=receipt.agent_pubkey,
            merkle_root=receipt.merkle_root,
            step_count=receipt.step_count,
            timestamp=time.time(),
            signature=receipt.signature,
            entry_hash=entry_hash,
        )

        self.entries.append(record)
        self._leaf_hashes.append(bytes.fromhex(entry_hash))

        if self.log_dir:
            entries_file = self.log_dir / "entries.jsonl"
            with open(entries_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record.to_dict()) + "\n")

        return record

    def get_root(self, tree_size: Optional[int] = None) -> str:
        """Computes the log Merkle root at a given tree size (defaults to current)."""
        limit = len(self._leaf_hashes) if tree_size is None else tree_size
        if limit < 0 or limit > len(self._leaf_hashes):
            raise ValueError(f"Invalid tree_size {limit} (current size is {len(self._leaf_hashes)})")
        return _compute_merkle_root(self._leaf_hashes[:limit]).hex()

    def create_checkpoint(self) -> LogCheckpoint:
        """
        Creates and signs a Signed Tree Head (STH) checkpoint of the current log state.
        """
        size = self.tree_size
        root = self.get_root(size)
        now = time.time()
        payload = f"{size}:{root}:{int(now)}".encode("utf-8")
        sig = self.signer.sign(payload)

        checkpoint = LogCheckpoint(
            tree_size=size,
            log_root=root,
            timestamp=now,
            signer_pubkey=self.signer.pubkey_hex,
            signature=sig,
        )

        if self.log_dir:
            cp_file = self.log_dir / "checkpoints.jsonl"
            with open(cp_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(checkpoint.to_dict()) + "\n")

        return checkpoint

    def get_inclusion_proof(self, log_index: int, tree_size: Optional[int] = None) -> LogInclusionProof:
        """Generates an audit inclusion proof for an entry index at a specified tree size."""
        size = self.tree_size if tree_size is None else tree_size
        if size < 0 or size > self.tree_size:
            raise ValueError(f"Invalid tree_size {size} (current size is {self.tree_size})")
        if log_index < 0 or log_index >= size:
            raise IndexError(f"Index {log_index} out of bounds for tree size {size}")

        leaves = self._leaf_hashes[:size]
        audit_path = _inclusion_path(log_index, leaves)

        entry = self.entries[log_index]
        return LogInclusionProof(
            log_index=log_index,
            entry_hash=entry.entry_hash,
            tree_size=size,
            log_root=_compute_merkle_root(leaves).hex(),
            audit_path=audit_path,
        )

    def get_consistency_proof(self, old_size: int, new_size: Optional[int] = None) -> ConsistencyProof:
        """
        Generates a consistency proof demonstrating that the tree at old_size is an exact
        unbroken prefix of the tree at new_size.
        """
        current_size = self.tree_size if new_size is None else new_size
        if old_size < 0 or old_size > current_size:
            raise ValueError(f"Invalid old_size {old_size} for current size {current_size}")

        old_root = self.get_root(old_size)
        new_root = self.get_root(current_size)

        # RFC 6962 PROOF(m, D[n]). Empty when old_size is 0 or equals new_size.
        if 0 < old_size < current_size:
            proof_nodes = _consistency_subproof(old_size, self._leaf_hashes[:current_size], True)
        else:
            proof_nodes = []
        delta_hashes = [h.hex() for h in proof_nodes]

        return ConsistencyProof(
            old_size=old_size,
            new_size=current_size,
            old_root=old_root,
            new_root=new_root,
            proof_hashes=delta_hashes,
        )

    @staticmethod
    def verify_inclusion_proof(proof: LogInclusionProof) -> bool:
        """Verifies that an entry is anchored in the log root (RFC 9162 section 2.1.3.2).

        The sibling order is derived from log_index and tree_size, so a proof cannot
        claim a different position for the entry than the one it was issued for.
        """
        if type(proof.log_index) is not int or type(proof.tree_size) is not int:
            return False
        fn = proof.log_index
        sn = proof.tree_size - 1
        if fn < 0 or fn > sn:
            return False
        try:
            r = bytes.fromhex(proof.entry_hash)
            if len(r) != 32:
                return False
            for step in proof.audit_path:
                if sn == 0:
                    return False
                p = bytes.fromhex(step["hash"])
                if len(p) != 32:
                    return False
                if fn & 1 or fn == sn:
                    if step.get("direction", "left") != "left":
                        return False
                    r = _compute_parent_hash(p, r)
                    if not fn & 1:
                        while not fn & 1 and fn != 0:
                            fn >>= 1
                            sn >>= 1
                else:
                    if step.get("direction", "right") != "right":
                        return False
                    r = _compute_parent_hash(r, p)
                fn >>= 1
                sn >>= 1
            expected_root = bytes.fromhex(proof.log_root)
        except (ValueError, KeyError, TypeError, AttributeError):
            return False
        return sn == 0 and len(expected_root) == 32 and hmac.compare_digest(r, expected_root)

    @staticmethod
    def verify_consistency_proof(proof: ConsistencyProof) -> Tuple[bool, str]:
        """
        Verifies that the tree with root old_root (size old_size) is a prefix of the
        tree with root new_root (size new_size), per RFC 9162 section 2.1.4.2.
        """
        first, second = proof.old_size, proof.new_size
        if type(first) is not int or type(second) is not int:
            return False, "Consistency proof sizes must be integers."
        if first < 0 or first > second:
            return False, f"Invalid sizes: old_size {first} > new_size {second}"

        try:
            old_root = bytes.fromhex(proof.old_root)
            new_root = bytes.fromhex(proof.new_root)
            path = [bytes.fromhex(h) for h in proof.proof_hashes]
        except (ValueError, TypeError, AttributeError):
            return False, "Malformed hex in consistency proof."

        if len(old_root) != 32 or len(new_root) != 32 or any(len(h) != 32 for h in path):
            return False, "Consistency proof hashes must be 32 bytes."

        if first == second:
            if first == 0 and not hmac.compare_digest(old_root, _EMPTY_TREE_HASH):
                return False, "old_root is not the empty-tree hash for old_size 0."
            if path:
                return False, "Proof for identical tree sizes must be empty."
            if not hmac.compare_digest(old_root, new_root):
                return False, "Mismatch between roots for identical tree sizes."
            return True, "Identical tree states verified."

        if first == 0:
            # Every tree extends the empty tree; only the old root can be checked.
            if path:
                return False, "Proof from the empty tree must be empty."
            if not hmac.compare_digest(old_root, _EMPTY_TREE_HASH):
                return False, "old_root is not the empty-tree hash for old_size 0."
            return True, "Verified: empty log consistently transitioned to initial state."

        if not path:
            return False, "Empty consistency proof for distinct tree sizes."

        # If old_size is an exact power of two, its root is the first node of the path.
        if first & (first - 1) == 0:
            path = [old_root] + path

        fn = first - 1
        sn = second - 1
        while fn & 1:
            fn >>= 1
            sn >>= 1

        fr = sr = path[0]
        for c in path[1:]:
            if sn == 0:
                return False, "Consistency proof is longer than the tree height allows."
            if fn & 1 or fn == sn:
                fr = _compute_parent_hash(c, fr)
                sr = _compute_parent_hash(c, sr)
                if not fn & 1:
                    while not fn & 1 and fn != 0:
                        fn >>= 1
                        sn >>= 1
            else:
                sr = _compute_parent_hash(sr, c)
            fn >>= 1
            sn >>= 1

        if sn != 0:
            return False, "Consistency proof is too short for the claimed tree sizes."
        if not hmac.compare_digest(fr, old_root):
            return False, "Recomputed old root does not match old_root."
        if not hmac.compare_digest(sr, new_root):
            return False, "Recomputed new root does not match new_root."
        return True, f"Verified append-only consistency: {first} entries extended to {second} entries."

    @staticmethod
    def verify_checkpoint(checkpoint: LogCheckpoint, signer: AgentSigner) -> bool:
        """Verifies a checkpoint against the specified signer and declared identity."""
        if (
            not isinstance(checkpoint.signer_pubkey, str)
            or checkpoint.signer_pubkey.lower() != signer.pubkey_hex.lower()
        ):
            return False
        payload = f"{checkpoint.tree_size}:{checkpoint.log_root}:{int(checkpoint.timestamp)}".encode("utf-8")
        return signer.verify(payload, checkpoint.signature)
