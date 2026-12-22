from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from agent_witness.consensus import MultiAgentConsensusEngine
from agent_witness.html_report import render_html_report
from agent_witness.models import StepType
from agent_witness.proof import export_proof_bundle
from agent_witness.receipt import WitnessEngine
from agent_witness.signer import AgentSigner


def _build_receipt():
    engine = WitnessEngine(
        agent_id="test-dossier-agent",
        model_id="claude-3-7-sonnet",
        system_prompt="Audit dossier generator test",
    )
    engine.record_step(StepType.OBSERVATION, "Balance is 10,000 USDC")
    engine.record_step(StepType.THOUGHT, "Evaluating swap route on Uniswap v3")
    engine.record_step(StepType.TOOL_CALL, "uniswap.exact_input_single(...)")
    engine.record_step(StepType.TOOL_RESULT, "tx=0x123abc confirmed")
    engine.record_step(StepType.DECISION, "Swap finalized")
    return engine.finalize_receipt()


def test_html_report_witness_receipt():
    receipt = _build_receipt()
    html_out = render_html_report(receipt, title="Witness Test Dossier")

    assert "<!DOCTYPE html>" in html_out
    assert "agent-witness" in html_out
    assert "test-dossier-agent" in html_out
    assert "claude-3-7-sonnet" in html_out
    assert receipt.merkle_root in html_out
    assert "uniswap.exact_input_single" in html_out
    assert "<svg" in html_out


def test_html_report_proof_bundle():
    receipt = _build_receipt()
    bundle = export_proof_bundle(receipt, step_index=2)

    html_out = render_html_report(bundle)
    assert "SELECTIVE DISCLOSURE VERIFIED" in html_out
    assert "uniswap.exact_input_single" in html_out
    assert bundle.merkle_root in html_out


def test_html_report_consensus_receipt():
    receipt = _build_receipt()
    signer = AgentSigner()
    engine = MultiAgentConsensusEngine.from_receipt(receipt, threshold=1)
    engine.add_attestation(signer, "subagent-alpha", "gpt-4o", "AUDITOR", verdict="APPROVE")
    con_receipt = engine.finalize()

    html_out = render_html_report(con_receipt)
    assert "CONSENSUS VERIFIED" in html_out
    assert "subagent-alpha" in html_out
    assert "AUDITOR" in html_out


def test_html_report_file_export():
    receipt = _build_receipt()
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as tf:
        out_path = tf.name

    try:
        render_html_report(receipt, output_file=out_path)
        content = Path(out_path).read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content
        assert receipt.agent_id in content
    finally:
        Path(out_path).unlink(missing_ok=True)


def test_html_report_escapes_untrusted_receipt_fields():
    """Receipts come from agents and are untrusted; nothing in them may be
    able to inject markup or script into the offline dossier."""
    import json as _json

    engine = WitnessEngine("agent-xss", "model-x", "prompt")
    engine.record_step(StepType.OBSERVATION, "obs")
    engine.record_step(StepType.DECISION, "done")
    data = _json.loads(_json.dumps(engine.finalize_receipt().to_dict()))
    data["merkle_root"] = "<script>alert('root')</script>"
    data["step_count"] = "<script>alert('count')</script>"
    data["steps"][0]["type"] = "<img src=x onerror=alert('type')>"
    data["steps"][1]["leaf_hash"] = '"><script>alert(\'leaf\')</script>'

    html_out = render_html_report(data)

    assert "<script>alert(" not in html_out
    assert "<img src=x" not in html_out.lower()
    assert "&lt;script&gt;alert(&#x27;root&#x27;)&lt;/script&gt;" in html_out


def test_html_report_escapes_non_integer_step_index():
    engine = WitnessEngine("agent-xss", "model-x", "prompt")
    engine.record_step(StepType.OBSERVATION, "obs")
    data = engine.finalize_receipt().to_dict()
    data["steps"][0]["index"] = "<b>idx</b>"

    html_out = render_html_report(data)

    assert "<b>idx</b>" not in html_out
    assert "&lt;b&gt;idx&lt;/b&gt;" in html_out


def test_html_report_escapes_consensus_verdict_and_title():
    from agent_witness.models import AgentAttestation, ConsensusReceipt

    att = AgentAttestation(
        agent_id="a1", agent_pubkey="<i>pk</i>", model_id="m", role="r",
        verdict="<script>alert('v')</script>", timestamp=0.0, signature="s",
    )
    rec = ConsensusReceipt(version="1", trajectory_id="t", merkle_root="00" * 32,
                           step_count=0, threshold=1, attestations=[att])
    html_out = render_html_report(rec, title="</title><script>alert('t')</script>")

    assert "<script>alert(" not in html_out
    assert "<i>pk</i>" not in html_out


def test_html_report_badge_reflects_failed_verification():
    receipt = _build_receipt()
    data = receipt.to_dict()
    data["steps"][1]["content"] = "Evaluating a different route"

    html_out = render_html_report(data)
    assert "CRYPTOGRAPHICALLY ATTESTED" not in html_out
    assert "VERIFICATION FAILED" in html_out

    assert "CRYPTOGRAPHICALLY ATTESTED" in render_html_report(receipt)


def test_html_report_bundle_badge_checks_signature():
    receipt = _build_receipt()
    bundle = export_proof_bundle(receipt, step_index=2).to_dict()
    bundle["signature"] = "00" * 64

    html_out = render_html_report(bundle)
    assert "SELECTIVE DISCLOSURE VERIFIED" not in html_out
    assert "VERIFICATION FAILED" in html_out


def test_html_report_consensus_badge_needs_quorum():
    receipt = _build_receipt()
    engine = MultiAgentConsensusEngine.from_receipt(receipt, threshold=2)
    engine.add_attestation(AgentSigner(), "subagent-alpha", "gpt-4o", "AUDITOR", verdict="APPROVE")
    con_receipt = engine.finalize()

    html_out = render_html_report(con_receipt)
    assert "CONSENSUS VERIFIED" not in html_out
    assert "VERIFICATION FAILED" in html_out


def test_html_report_redacted_receipt_still_verifies():
    from agent_witness.redaction import RedactionEngine

    receipt = _build_receipt()
    redacted = RedactionEngine.redact_receipt(receipt, redact_steps=[1]).to_dict()
    assert "CRYPTOGRAPHICALLY ATTESTED" in render_html_report(redacted)
