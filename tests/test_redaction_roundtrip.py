import json

from agent_witness.models import StepType
from agent_witness.receipt import WitnessEngine
from agent_witness.redaction import RedactionEngine


def test_redaction_keeps_source_receipt_unchanged_after_json_roundtrip():
    """Producing a shareable receipt must not alter the original evidence."""
    engine = WitnessEngine("audit-test", "test-model", "Test policy")
    engine.record_step(StepType.OBSERVATION, "Public summary")
    engine.record_step(StepType.TOOL_RESULT, "Private test fixture", labels=["internal"])
    receipt = engine.finalize_receipt()
    original = receipt.to_dict()

    # Test both supported input representations; neither may be mutated.
    for source in (receipt, json.loads(json.dumps(original))):
        redacted = RedactionEngine.redact_receipt(source, redact_steps=[1])
        assert receipt.to_dict() == original
        if isinstance(source, dict):
            assert source == original
        assert redacted.merkle_root == receipt.merkle_root

        serialized = json.dumps(redacted.to_dict())
        assert "Private test fixture" not in serialized
        assert "internal" not in serialized
        assert "Public summary" in serialized
        valid, message = RedactionEngine.verify_selective_disclosure(json.loads(serialized))
        assert valid, message
