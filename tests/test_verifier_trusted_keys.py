"""A receipt names its own key, so only a pinned key proves who signed it."""

import json
import subprocess
import sys
from pathlib import Path

from agent_witness.mcp_server import WitnessMCPServer
from agent_witness.signer import AgentSigner
from agent_witness.verifier import verify_trajectory_integrity

from test_verifier import create_sample_receipt


def _sig_check(report):
    return next(c for c in report.checks if c.name == "SIGNATURE_AUTHENTICITY")


def test_forged_receipt_passes_without_pins_but_is_marked_unpinned():
    # Anyone can make a key and sign a receipt that claims to be test-agent-alpha.
    forged, _attacker, _ = create_sample_receipt(AgentSigner())
    report = verify_trajectory_integrity(forged)
    check = _sig_check(report)
    assert check.status == "PASS"
    assert check.metadata["key_pinned"] is False
    assert "not pinned" in check.details


def test_trusted_key_rejects_a_receipt_signed_by_another_key():
    real = AgentSigner()
    forged, _attacker, _ = create_sample_receipt(AgentSigner())
    report = verify_trajectory_integrity(forged, trusted_pubkeys={"test-agent-alpha": real.pubkey_hex})
    assert report.is_valid is False
    check = _sig_check(report)
    assert check.status == "FAIL"
    assert "trusted key" in check.details


def test_trusted_key_rejects_a_matching_pubkey_field_with_a_bad_signature():
    real = AgentSigner()
    forged, _attacker, _ = create_sample_receipt(AgentSigner())
    forged.agent_pubkey = real.pubkey_hex  # claim the real key, keep the forged signature
    report = verify_trajectory_integrity(forged, trusted_pubkeys={"test-agent-alpha": real.pubkey_hex})
    assert _sig_check(report).status == "FAIL"


def test_trusted_key_accepts_the_real_agent():
    receipt, signer, _ = create_sample_receipt()
    report = verify_trajectory_integrity(receipt, trusted_pubkeys={"test-agent-alpha": signer.pubkey_hex.upper()})
    assert report.is_valid is True
    check = _sig_check(report)
    assert check.metadata["key_source"] == "trusted"
    assert check.metadata["key_pinned"] is True


def test_agent_outside_the_trusted_set_fails():
    receipt, signer, _ = create_sample_receipt()
    report = verify_trajectory_integrity(receipt, trusted_pubkeys={"someone-else": signer.pubkey_hex})
    assert _sig_check(report).status == "FAIL"
    assert "not in the trusted key set" in _sig_check(report).details


def _cli(*args):
    root = Path(__file__).parent.parent
    return subprocess.run(
        [sys.executable, "-m", "agent_witness.cli", *args],
        cwd=str(root), capture_output=True, text=True, env={"PYTHONPATH": str(root)},
    )


def _write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)


def test_cli_verify_with_trusted_keys(tmp_path):
    receipt, signer, _ = create_sample_receipt()
    rfile = _write(tmp_path, "r.json", receipt.to_dict())

    plain = _cli("verify", rfile)
    assert plain.returncode == 0, plain.stderr
    assert "--trusted-keys" in plain.stdout

    good = _cli("verify", rfile, "--trusted-keys", _write(tmp_path, "good.json", {"test-agent-alpha": signer.pubkey_hex}))
    assert good.returncode == 0, good.stdout + good.stderr
    assert "trusted key for agent test-agent-alpha" in good.stdout

    bad = _cli("verify", rfile, "--trusted-keys", _write(tmp_path, "bad.json", {"test-agent-alpha": AgentSigner().pubkey_hex}))
    assert bad.returncode == 1


def test_cli_audit_with_trusted_keys(tmp_path):
    receipt, _signer, _ = create_sample_receipt()
    rfile = _write(tmp_path, "r.json", receipt.to_dict())
    keys = _write(tmp_path, "k.json", {"test-agent-alpha": AgentSigner().pubkey_hex})
    out = _cli("audit", rfile, "--trusted-keys", keys, "--json")
    assert out.returncode == 1, out.stderr
    data = json.loads(out.stdout)
    assert data["is_valid"] is False


def test_mcp_audit_with_trusted_keys(tmp_path):
    server = WitnessMCPServer(log_dir=str(tmp_path / "log"))
    receipt, signer, _ = create_sample_receipt()
    args = {"receipt": receipt.to_dict()}
    ok = server.handle_call_tool("witness_audit_trajectory", {**args, "trusted_pubkeys": {"test-agent-alpha": signer.pubkey_hex}})
    assert ok["is_valid"] is True
    bad = server.handle_call_tool("witness_audit_trajectory", {**args, "trusted_pubkeys": {"test-agent-alpha": AgentSigner().pubkey_hex}})
    assert bad["is_valid"] is False
    err = server.handle_call_tool("witness_audit_trajectory", {**args, "trusted_pubkeys": ["nope"]})
    assert "error" in err
