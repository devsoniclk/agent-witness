"""A SHA-256 log proof must contain full-sized digests."""

import hashlib
import unittest

from agent_witness.log import TransparencyLog
from agent_witness.models import ConsistencyProof, LogInclusionProof


class LogHashLengthTests(unittest.TestCase):
    def test_single_leaf_inclusion_requires_sha256_length(self):
        for digest in ("", "aa", "aa" * 33):
            with self.subTest(digest=digest):
                proof = LogInclusionProof(0, digest, 1, digest, [])
                self.assertFalse(TransparencyLog.verify_inclusion_proof(proof))
        digest = hashlib.sha256(b"fixture").hexdigest()
        self.assertTrue(TransparencyLog.verify_inclusion_proof(
            LogInclusionProof(0, digest, 1, digest, [])
        ))

    def test_identical_size_consistency_requires_sha256_length(self):
        for digest in ("", "aa", "aa" * 33):
            with self.subTest(digest=digest):
                proof = ConsistencyProof(1, 1, digest, digest, [])
                self.assertFalse(TransparencyLog.verify_consistency_proof(proof)[0])
        digest = hashlib.sha256(b"fixture").hexdigest()
        self.assertTrue(TransparencyLog.verify_consistency_proof(
            ConsistencyProof(1, 1, digest, digest, [])
        )[0])

    def test_empty_tree_transition_rejects_short_new_root(self):
        empty = hashlib.sha256(b"").hexdigest()
        proof = ConsistencyProof(0, 1, empty, "aa", [])
        self.assertFalse(TransparencyLog.verify_consistency_proof(proof)[0])

    def test_identical_empty_trees_require_the_canonical_root(self):
        empty = hashlib.sha256(b"").hexdigest()
        arbitrary = hashlib.sha256(b"not empty").hexdigest()
        self.assertFalse(TransparencyLog.verify_consistency_proof(
            ConsistencyProof(0, 0, arbitrary, arbitrary, [])
        )[0])
        self.assertTrue(TransparencyLog.verify_consistency_proof(
            ConsistencyProof(0, 0, empty, empty, [])
        )[0])

    def test_inclusion_rejects_non_integer_positions(self):
        digest = hashlib.sha256(b"fixture").hexdigest()
        for index, size in ((False, 1), (0, True), (0.0, 1), (0, 1.0), ("0", 1), (0, "1"), (None, 1)):
            with self.subTest(index=index, size=size):
                self.assertFalse(TransparencyLog.verify_inclusion_proof(
                    LogInclusionProof(index, digest, size, digest, [])
                ))

    def test_consistency_rejects_non_integer_sizes(self):
        digest = hashlib.sha256(b"fixture").hexdigest()
        for first, second in ((True, 1), (1, True), (1.0, 1), (1, 1.0), ("1", 1), (1, None)):
            with self.subTest(first=first, second=second):
                self.assertFalse(TransparencyLog.verify_consistency_proof(
                    ConsistencyProof(first, second, digest, digest, [])
                )[0])
