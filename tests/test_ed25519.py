import pytest

from agent_witness import ed25519
from agent_witness.consensus import MultiAgentConsensusEngine, verify_consensus_receipt
from agent_witness.credentials import AgentCredentialEngine
from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.signer import AgentSigner, verify_signature
from agent_witness.verifier import verify_trajectory_integrity

# RFC 8032 section 7.1, tests 1 to 3: (seed, public key, message, signature)
RFC8032_VECTORS = [
    (
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    ),
    (
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "72",
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    ),
    (
        "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        "af82",
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    ),
]


@pytest.fixture(params=[False, True], ids=["pure-python", "cryptography"])
def backend(request, monkeypatch):
    if request.param and not ed25519.HAVE_CRYPTOGRAPHY:
        pytest.skip("cryptography is not installed")
    monkeypatch.setattr(ed25519, "HAVE_CRYPTOGRAPHY", request.param)
    return request.param


@pytest.mark.parametrize("seed,public,message,signature", RFC8032_VECTORS)
def test_rfc8032_vectors(backend, seed, public, message, signature):
    seed_b, msg_b = bytes.fromhex(seed), bytes.fromhex(message)
    assert ed25519.public_key(seed_b).hex() == public
    assert ed25519.sign(seed_b, msg_b).hex() == signature
    assert ed25519.verify(bytes.fromhex(public), msg_b, bytes.fromhex(signature))


def test_verify_rejects_bad_input(backend):
    seed, public, _, signature = RFC8032_VECTORS[1]
    pub, sig = bytes.fromhex(public), bytes.fromhex(signature)
    assert not ed25519.verify(pub, b"\x73", sig)
    assert not ed25519.verify(pub, b"\x72", sig[:-1] + bytes([sig[-1] ^ 1]))
    assert not ed25519.verify(pub[:31], b"\x72", sig)
    assert not ed25519.verify(pub, b"\x72", sig[:63])
    # s must be below the group order
    big_s = sig[:32] + (2**255 - 1).to_bytes(32, "little")
    assert not ed25519.verify(pub, b"\x72", big_s)


def test_seed_must_be_32_bytes():
    with pytest.raises(ValueError):
        AgentSigner(private_key_hex="ab" * 16)


def test_signer_round_trip_and_public_verification():
    signer = AgentSigner()
    sig = signer.sign(b"hello")
    assert len(sig) == 128
    assert signer.verify(b"hello", sig)
    assert verify_signature(signer.pubkey_hex, b"hello", sig)
    assert AgentSigner.verify_with_pubkey(signer.pubkey_hex, b"hello", sig)
    assert not verify_signature(AgentSigner().pubkey_hex, b"hello", sig)
    assert not verify_signature(signer.pubkey_hex, b"hello", "not-hex")
    # Restoring from the private key gives the same identity
    assert AgentSigner(signer.private_key_hex).pubkey_hex == signer.pubkey_hex


def _receipt():
    engine = WitnessEngine("agent-1", "model-x", "prompt", signer=AgentSigner())
    engine.record_step(StepType.THOUGHT, "check balance")
    engine.record_step(StepType.DECISION, "send 10 USDC")
    return engine.finalize_receipt()


def test_receipt_verifies_with_public_key_only():
    receipt = _receipt()
    assert WitnessEngine.verify_receipt(receipt)


def test_receipt_rejects_wrong_expected_signer():
    receipt = _receipt()
    assert not WitnessEngine.verify_receipt(receipt, AgentSigner())


def test_forged_receipt_fails_without_signer():
    receipt = _receipt()
    attacker = AgentSigner()
    payload = f"{receipt.agent_id}:{receipt.model_id}:{receipt.system_prompt_hash}:{receipt.merkle_root}:{receipt.step_count}"
    receipt.signature = attacker.sign(payload.encode("utf-8"))  # signed by someone else
    assert not WitnessEngine.verify_receipt(receipt)
    report = verify_trajectory_integrity(receipt)
    sig_checks = [c for c in report.checks if c.name == "SIGNATURE_AUTHENTICITY"]
    assert sig_checks and sig_checks[0].status == "FAIL"


def test_genuine_receipt_passes_forensic_audit_without_signer():
    report = verify_trajectory_integrity(_receipt())
    sig_checks = [c for c in report.checks if c.name == "SIGNATURE_AUTHENTICITY"]
    assert sig_checks[0].status == "PASS"


def test_consensus_rejects_forged_attestation_without_signers():
    engine = MultiAgentConsensusEngine.from_receipt(_receipt(), threshold=2)
    for role in ("PLANNER", "AUDITOR"):
        engine.add_attestation(signer=AgentSigner(), agent_id=role.lower(), model_id="m", role=role, verdict="APPROVE")
    consensus = engine.finalize()
    ok, _ = verify_consensus_receipt(consensus)
    assert ok

    consensus.attestations[1].signature = AgentSigner().sign(b"something else")
    ok, report = verify_consensus_receipt(consensus)
    assert not ok
    assert "auditor" in report["signature_failures"]


def test_credential_from_another_engine_verifies_and_tampering_fails():
    issuer = AgentCredentialEngine()
    agent = AgentSigner()
    cred = issuer.issue_credential("agent-1", agent.pubkey_hex)

    stranger = AgentCredentialEngine()  # different local key, as in the CLI
    assert stranger.verify_credential(cred).is_valid

    cred.credential_subject.max_financial_limit = 10_000_000.0
    report = stranger.verify_credential(cred)
    assert not report.is_valid
