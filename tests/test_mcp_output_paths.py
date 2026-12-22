from __future__ import annotations

import json

from agent_witness.mcp_server import WitnessMCPServer


def _server(tmp_path):
    server = WitnessMCPServer(log_dir=str(tmp_path / ".witness_log"))
    server.handle_call_tool("witness_record_action", {"step_type": "observation", "content": "hello"})
    return server


def test_finalize_refuses_non_receipt_extension(tmp_path):
    # A prompt injected agent must not be able to overwrite shell profiles
    # or authorized_keys through an output_file argument.
    target = tmp_path / ".bashrc"
    target.write_text("original\n")
    server = _server(tmp_path)
    res = server.handle_call_tool("witness_finalize_receipt", {"output_file": str(target)})
    assert "error" in res
    assert target.read_text() == "original\n"
    # The session is not consumed by a refused write.
    assert server.last_receipt is None


def test_dossier_refuses_non_html_and_symlinks(tmp_path):
    server = _server(tmp_path)
    server.handle_call_tool("witness_finalize_receipt", {})
    victim = tmp_path / "authorized_keys"
    victim.write_text("ssh-ed25519 AAAA user\n")

    res = server.handle_call_tool("witness_generate_dossier", {"output_file": str(victim)})
    assert "error" in res

    link = tmp_path / "report.html"
    link.symlink_to(victim)
    res = server.handle_call_tool("witness_generate_dossier", {"output_file": str(link)})
    assert "error" in res
    assert victim.read_text() == "ssh-ed25519 AAAA user\n"


def test_json_outputs_refuse_symlinks(tmp_path):
    server = _server(tmp_path)
    server.handle_call_tool("witness_finalize_receipt", {})
    victim = tmp_path / "victim.txt"
    victim.write_text("keep\n")
    for tool, extra in (
        ("witness_export_proof", {"step_index": 0}),
        ("witness_redact_receipt", {"redact_steps": [0]}),
    ):
        link = tmp_path / f"{tool}.json"
        link.symlink_to(victim)
        res = server.handle_call_tool(tool, {"output_file": str(link), **extra})
        assert "error" in res, tool
    assert victim.read_text() == "keep\n"


def test_allowed_extensions_still_write(tmp_path):
    server = _server(tmp_path)
    rec = tmp_path / "out" / "trade.WITNESS"
    res = server.handle_call_tool("witness_finalize_receipt", {"output_file": str(rec)})
    assert res["status"] == "finalized"
    assert json.loads(rec.read_text())["merkle_root"] == res["merkle_root"]

    html = tmp_path / "Dossier.HTM"
    res = server.handle_call_tool("witness_generate_dossier", {"output_file": str(html)})
    assert res["status"] == "generated"
    assert html.read_text().startswith("<!DOCTYPE html>")
