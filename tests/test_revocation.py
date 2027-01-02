from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.revocation import (
    RevocationEntry,
    RevocationReason,
    RevocationRegistry,
)
from agent_witness.signer import AgentSigner


def test_revocation_registry_lifecycle():
    with tempfile.TemporaryDirectory() as tmpdir:
        reg_file = Path(tmpdir) / "revocations.json"
        reg = RevocationRegistry(storage_path=reg_file)

        agent_pubkey = "a1b2c3d4" * 8
        is_rev, entry = reg.is_revoked(agent_pubkey)
        assert is_rev is False
        assert entry is None

        # Issue non-revocation attestation
        att = reg.attest_non_revocation(agent_pubkey)
        assert att.is_active is True
        assert att.target_identifier == agent_pubkey
        assert att.registry_size == 0

        # Revoke agent
        entry = reg.revoke(
            target_identifier=agent_pubkey,
            target_type="AGENT_PUBKEY",
            reason=RevocationReason.OPERATOR_KILL_SWITCH,
            emergency_halt=True,
        )
        assert entry.target_identifier == agent_pubkey
        assert entry.reason == RevocationReason.OPERATOR_KILL_SWITCH

        is_rev2, entry2 = reg.is_revoked(agent_pubkey)
        assert is_rev2 is True
        assert entry2 is not None
        assert entry2.entry_id == entry.entry_id

        # Verify persistence reload
        reg_reloaded = RevocationRegistry(storage_path=reg_file)
        is_rev3, _ = reg_reloaded.is_revoked(agent_pubkey)
        assert is_rev3 is True


def test_revocation_receipt_gate():
    signer = AgentSigner()
    reg = RevocationRegistry()

    engine = WitnessEngine(agent_id="agent-rogue", model_id="qwen", system_prompt="Test", signer=signer)
    engine.record_step(StepType.DECISION, "Attempt unauthorized withdrawal")
    receipt = engine.finalize_receipt()

    # Initially active
    active, err = reg.verify_witness_receipt_active(receipt)
    assert active is True
    assert err is None

    # Kill switch triggered
    reg.revoke(receipt.agent_pubkey, reason=RevocationReason.ROGUE_BEHAVIOR)

    active2, err2 = reg.verify_witness_receipt_active(receipt)
    assert active2 is False
    assert "revoked: ROGUE_BEHAVIOR" in err2


def test_unreadable_registry_fails_closed(tmp_path):
    """A corrupt or truncated registry must not load as an empty one: that
    would report revoked agents as active and the next revoke() would
    overwrite the file, losing every earlier revocation."""
    reg_file = tmp_path / "revocations.json"
    reg = RevocationRegistry(storage_path=reg_file)
    reg.revoke("compromised-key", reason=RevocationReason.KEY_COMPROMISE)

    good = reg_file.read_text()
    reg_file.write_text(good[: len(good) // 2])  # simulate a truncated write

    with pytest.raises(ValueError, match="could not be read"):
        RevocationRegistry(storage_path=reg_file)
    assert reg_file.read_text() == good[: len(good) // 2]


def test_save_replaces_registry_without_leaving_temp_files(tmp_path):
    reg_file = tmp_path / "revocations.json"
    reg = RevocationRegistry(storage_path=reg_file)
    reg.revoke("key-1")
    reg.revoke("key-2")

    assert sorted(p.name for p in tmp_path.iterdir()) == ["revocations.json"]
    reloaded = RevocationRegistry(storage_path=reg_file)
    assert reloaded.is_revoked("key-1")[0] and reloaded.is_revoked("key-2")[0]


def test_cli_check_refuses_unreadable_registry(tmp_path):
    import json
    import subprocess
    import sys

    repo_root = Path(__file__).parent.parent
    reg_file = tmp_path / "revocations.json"
    RevocationRegistry(storage_path=reg_file).revoke("compromised-key")
    reg_file.write_text(reg_file.read_text()[:40])

    res = subprocess.run(
        [sys.executable, "-m", "agent_witness.cli", "revocation", "check", "compromised-key",
         "--registry-file", str(reg_file)],
        cwd=str(repo_root), capture_output=True, text=True, env={"PYTHONPATH": str(repo_root)},
    )
    assert res.returncode == 2
    assert "could not be read" in res.stderr
    assert "ACTIVE" not in res.stdout


def test_empty_registry_file_loads_as_empty(tmp_path):
    reg_file = tmp_path / "revocations.json"
    reg_file.write_text("")
    reg = RevocationRegistry(storage_path=reg_file)
    assert reg.list_entries() == []


@pytest.mark.parametrize("content", ["{}", '{"entries": {}}', '{"entries": null}', '{"entries": ""}'])
def test_nonempty_registry_requires_an_entries_list(tmp_path, content):
    reg_file = tmp_path / "revocations.json"
    reg_file.write_text(content)
    with pytest.raises(ValueError, match="could not be read"):
        RevocationRegistry(storage_path=reg_file)
    assert reg_file.read_text() == content
