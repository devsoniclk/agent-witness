"""Consensus verification against keys and weights the verifier trusts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from agent_witness.consensus import (
    BFTConsensusCertificate,
    BFTVote,
    BFTVoteType,
    ByzantineConsensusEngine,
    MultiAgentConsensusEngine,
    verify_bft_certificate,
    verify_consensus_receipt,
)
from agent_witness.signer import AgentSigner

ROOT = "cd" * 32
NAMES = ["alpha", "bravo", "charlie", "delta"]


def honest_round():
    signers = {n: AgentSigner() for n in NAMES}
    engine = ByzantineConsensusEngine("traj-t", ROOT, {n: 1 for n in NAMES}, signers=signers)
    for n in NAMES[:3]:
        engine.cast_prevote(signers[n], n, verdict="APPROVE", round=1)
        engine.cast_precommit(signers[n], n, verdict="APPROVE", round=1)
    cert = engine.finalize(round=1)
    keys = {n: s.pubkey_hex for n, s in signers.items()}
    return cert, signers, keys


def forged_precommit(agent_id, signer, weight=1, verdict="APPROVE", root=ROOT, rnd=1, vote_type=BFTVoteType.PRECOMMIT):
    vote = BFTVote(
        agent_id=agent_id,
        agent_pubkey=signer.pubkey_hex,
        round=rnd,
        vote_type=vote_type,
        merkle_root=root,
        verdict=verdict,
        weight=weight,
    )
    vote.signature = signer.sign(vote.get_signing_payload())
    return vote.to_dict()


def forged_cert(precommits, quorum=3):
    return BFTConsensusCertificate(
        certificate_id="c-forged",
        trajectory_id="t",
        merkle_root=ROOT,
        round=1,
        total_validators=4,
        byzantine_threshold_f=1,
        quorum_threshold=quorum,
        total_weight=4,
        committed_weight=quorum,
        is_finalized=True,
        prevotes=[],
        precommits=precommits,
        slashed_agents=[],
        evidence=[],
    )


def test_honest_certificate_verifies_with_public_keys_only():
    cert, _signers, keys = honest_round()
    ok, report = verify_bft_certificate(cert, trusted_pubkeys=keys, validator_weights={n: 1 for n in NAMES})
    assert ok is True
    assert report["valid_precommit_weight"] == 3
    assert report["unverified_precommits"] == [] and report["untrusted_agents"] == []


def test_self_made_keys_pass_without_trust_but_are_reported():
    attackers = [AgentSigner() for _ in range(3)]
    cert = forged_cert([forged_precommit(f"fake-{i}", s) for i, s in enumerate(attackers)])
    ok, report = verify_bft_certificate(cert)
    assert ok is True
    assert report["unverified_precommits"] == ["fake-0", "fake-1", "fake-2"]


def test_self_made_keys_fail_against_trusted_keys():
    _cert, _signers, keys = honest_round()
    attackers = [AgentSigner() for _ in range(3)]
    cert = forged_cert([forged_precommit(f"fake-{i}", s) for i, s in enumerate(attackers)])
    ok, report = verify_bft_certificate(cert, trusted_pubkeys=keys)
    assert ok is False
    assert report["untrusted_agents"] == ["fake-0", "fake-1", "fake-2"]
    assert report["valid_precommit_weight"] == 0


def test_impersonating_a_trusted_validator_fails():
    _cert, _signers, keys = honest_round()
    attacker = AgentSigner()
    cert = forged_cert([forged_precommit(n, attacker) for n in NAMES[:3]])
    ok, report = verify_bft_certificate(cert, trusted_pubkeys=keys)
    assert ok is False
    assert report["valid_precommit_weight"] == 0
    # The forged votes fail the signature audit and are recorded as evidence.
    assert set(NAMES[:3]) <= set(report["slashed_agents"])


def test_duplicate_precommits_count_once():
    signer = AgentSigner()
    vote = forged_precommit("alpha", signer)
    cert = forged_cert([vote, dict(vote), dict(vote)])
    ok, report = verify_bft_certificate(cert, trusted_pubkeys={"alpha": signer.pubkey_hex})
    assert ok is False
    assert report["valid_precommit_weight"] == 1
    assert report["duplicate_precommits"] == ["alpha", "alpha"]


def test_one_key_under_many_names_counts_once():
    signer = AgentSigner()
    cert = forged_cert([forged_precommit(f"sock-{i}", signer) for i in range(3)])
    ok, report = verify_bft_certificate(cert)
    assert ok is False
    assert report["valid_precommit_weight"] == 1


def test_pinned_weights_override_claimed_weights_and_quorum():
    signer = AgentSigner()
    cert = forged_cert([forged_precommit("alpha", signer, weight=100)], quorum=1)
    weights = {n: 1 for n in NAMES}
    ok, report = verify_bft_certificate(cert, trusted_pubkeys={"alpha": signer.pubkey_hex}, validator_weights=weights)
    assert ok is False
    assert report["valid_precommit_weight"] == 1
    assert report["quorum_threshold"] == 3


def test_reject_other_root_other_round_and_prevotes_do_not_count():
    signers = {n: AgentSigner() for n in NAMES}
    keys = {n: s.pubkey_hex for n, s in signers.items()}
    precommits = [
        forged_precommit("alpha", signers["alpha"]),
        forged_precommit("bravo", signers["bravo"], verdict="REJECT"),
        forged_precommit("charlie", signers["charlie"], root="ef" * 32),
        forged_precommit("delta", signers["delta"], rnd=2),
    ]
    ok, report = verify_bft_certificate(forged_cert(precommits, quorum=2), trusted_pubkeys=keys)
    assert ok is False
    assert report["valid_precommit_weight"] == 1


def test_consensus_receipt_trusted_keys_exclude_strangers():
    known, stranger = AgentSigner(), AgentSigner()
    engine = MultiAgentConsensusEngine("traj-k", "12" * 32, 3, threshold=2)
    engine.add_attestation(known, "known", "m", "AUDITOR", "APPROVE")
    engine.add_attestation(stranger, "stranger", "m", "RISK", "APPROVE")
    receipt = engine.finalize()

    ok, report = verify_consensus_receipt(receipt, trusted_pubkeys={"known": known.pubkey_hex})
    assert ok is False
    assert report["approved_count"] == 1
    assert report["untrusted_agents"] == ["stranger"]

    ok, _ = verify_consensus_receipt(
        receipt, trusted_pubkeys={"known": known.pubkey_hex, "stranger": stranger.pubkey_hex}
    )
    assert ok is True


def test_consensus_receipt_wrong_trusted_key_fails():
    real, other = AgentSigner(), AgentSigner()
    engine = MultiAgentConsensusEngine("traj-w", "12" * 32, 3, threshold=1)
    engine.add_attestation(real, "a", "m", "AUDITOR", "APPROVE")
    ok, report = verify_consensus_receipt(engine.finalize(), trusted_pubkeys={"a": other.pubkey_hex})
    assert ok is False
    assert report["signature_failures"] == ["a"]


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "agent_witness.cli", *args],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent.parent,
    )


def test_cli_bft_round_keys_out_then_verify_with_trusted_keys(tmp_path):
    cert_path, keys_path = tmp_path / "cert.json", tmp_path / "keys.json"
    out = _cli("consensus", "bft-round", "--root", ROOT, "--out", str(cert_path), "--keys-out", str(keys_path))
    assert out.returncode == 0, out.stdout + out.stderr

    out = _cli("consensus", "bft-verify", str(cert_path), "--trusted-keys", str(keys_path))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "VERIFIED VALID" in out.stdout

    keys = json.loads(keys_path.read_text())
    # Two of four validators no longer match, so only 2 of the 3 needed votes count.
    keys["agent-1"]["public_key"] = AgentSigner().pubkey_hex
    keys["agent-2"]["public_key"] = AgentSigner().pubkey_hex
    keys_path.write_text(json.dumps(keys))
    out = _cli("consensus", "bft-verify", str(cert_path), "--trusted-keys", str(keys_path))
    assert out.returncode == 1
    assert "REJECTED" in out.stdout
