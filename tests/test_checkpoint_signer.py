"""Checkpoints must identify the key that actually signed them."""

import unittest
from dataclasses import replace

from agent_witness.log import TransparencyLog
from agent_witness.signer import AgentSigner


class CheckpointSignerTests(unittest.TestCase):
    def test_checkpoint_requires_matching_signer_identity(self):
        signer = AgentSigner("01" * 32)
        other = AgentSigner("02" * 32)
        checkpoint = TransparencyLog(signer=signer).create_checkpoint()

        self.assertTrue(TransparencyLog.verify_checkpoint(checkpoint, signer))
        self.assertTrue(TransparencyLog.verify_checkpoint(
            replace(checkpoint, signer_pubkey=signer.pubkey_hex.upper()), signer
        ))
        self.assertFalse(TransparencyLog.verify_checkpoint(checkpoint, other))
        for claimed in (other.pubkey_hex, "", None):
            with self.subTest(claimed=claimed):
                self.assertFalse(TransparencyLog.verify_checkpoint(
                    replace(checkpoint, signer_pubkey=claimed), signer
                ))
