from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .batch_anchor import BatchAnchorEngine, EpochBatchReceipt
from .compliance import ComplianceAnomalyDetector
from .consensus import MultiAgentConsensusEngine, verify_consensus_receipt
from .html_report import render_html_report
from .log import TransparencyLog
from .models import (
    AgentAttestation,
    ConsensusReceipt,
    DeliberationStep,
    ProofBundle,
    StepType,
    WitnessReceipt,
)
from .blinded import BlindedAttestationEngine, BlindedReceipt
from .credentials import AgentCredentialEngine, VerifiableAgentCredential, pubkey_to_did_key
from .delegation import DelegationCapability, DelegationDAGVerifier, create_delegation_grant
from .dispute import ArbitrationEngine, DisputeClaim, DisputeType
from .multichain import MultiChainAnchorDispatcher
from .policy import (
    DisallowedToolsRule,
    ExecutionDurationRule,
    MaxStepsRule,
    PolicyGuard,
    RequiredApprovalRule,
    StepRepetitionRule,
)
from .proof import check_proof_bundle, export_proof_bundle
from .receipt import WitnessEngine
from .redaction import RedactionEngine
from .revocation import RevocationReason, RevocationRegistry
from .signer import AgentSigner
from .streaming import StreamingActionSession
from .verifier import verify_trajectory_integrity
from .zk_proof import ZKAttestationProof, ZKConstraintSet, ZKProofEngine
from .zkvm import ZKVMDeliberationEngine, ZKVMReceipt
from .crosschain import CrossChainAttestationDispatcher
from .rollup import RollupBatchAggregator, RollupBatchReceipt, RollupInclusionProof


_JSON_SUFFIXES = (".json", ".witness")
_HTML_SUFFIXES = (".html", ".htm")


def _output_path(out_file: Any, suffixes: tuple) -> Path:
    """Checks an output path an agent asked a tool to write.

    The path comes from the model, so a prompt injection could otherwise
    point it at a shell profile or ``authorized_keys``. Only files with the
    tool's own extensions are written, and never through a symbolic link.
    """
    p = Path(str(out_file))
    if p.suffix.lower() not in suffixes:
        raise ValueError(f"output_file must end in {' or '.join(suffixes)}")
    if p.is_symlink():
        raise ValueError("output_file must not be a symbolic link")
    return p


def _write_output(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(p, flags, 0o644), "w", encoding="utf-8") as f:
        f.write(text)


class WitnessMCPServer:
    """
    Standard-compliant Model Context Protocol (MCP) stdio server for agent-witness.
    Provides cryptographic action attestation, Merkle audit trees, transparency logging,
    selective disclosure redaction, policy governance, and multi-agent consensus to AI agents.
    """

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        agent_id: str = "agent-mcp-witness",
        model_id: str = "openbot-v1",
        system_prompt: str = "Autonomous Agent Attestation System",
        log_dir: str = ".witness_log",
    ):
        self.agent_id = agent_id
        self.model_id = model_id
        self.system_prompt = system_prompt
        self.log_dir = log_dir
        self.signer = AgentSigner()
        self.engine = WitnessEngine(
            agent_id=self.agent_id,
            model_id=self.model_id,
            system_prompt=self.system_prompt,
            signer=self.signer,
        )
        self.last_receipt: Optional[WitnessReceipt] = None
        self.log = TransparencyLog(log_dir=self.log_dir, signer=self.signer)
        self.active_consensus: Dict[str, MultiAgentConsensusEngine] = {}
        self.active_sessions: Dict[str, StreamingActionSession] = {}
        self.multichain_dispatcher = MultiChainAnchorDispatcher(signer=self.signer)
        self.compliance_detector = ComplianceAnomalyDetector(signer=self.signer)
        self.credential_engine = AgentCredentialEngine(issuer_signer=self.signer)
        self.zk_engine = ZKProofEngine(signer=self.signer)
        self.revocation_registry = RevocationRegistry(authority_signer=self.signer)

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "witness_record_action",
                "description": "Record an agent deliberation step (observation, thought, tool_call, tool_result, decision) with deterministic cryptographic leaf hashing.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "step_type": {
                            "type": "string",
                            "enum": ["observation", "thought", "tool_call", "tool_result", "decision"],
                            "description": "Type of action or deliberation step.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Detailed text content or serialized execution payload of the step.",
                        },
                        "metadata": {
                            "type": "object",
                            "description": "Optional arbitrary metadata dictionary (e.g., latency, tool name, parameters).",
                        },
                    },
                    "required": ["step_type", "content"],
                },
            },
            {
                "name": "witness_finalize_receipt",
                "description": "Compile recorded steps into an RFC 6962 Merkle Action Tree, sign the Merkle Root with the agent key, and return an immutable WitnessReceipt.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "output_file": {
                            "type": "string",
                            "description": "Optional file path to persist the signed WitnessReceipt JSON; must end in .json or .witness.",
                        },
                    },
                },
            },
            {
                "name": "witness_audit_trajectory",
                "description": "Execute comprehensive multi-layer forensic audit on a deliberation trajectory (checking step continuity, timestamps, leaf hashes, Merkle root, signatures, log inclusion, consensus).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt": {
                            "type": "object",
                            "description": "Optional inline receipt JSON dictionary. If omitted, audits the last finalized receipt.",
                        },
                        "receipt_file": {
                            "type": "string",
                            "description": "Optional path to a receipt JSON file.",
                        },
                        "log_dir": {
                            "type": "string",
                            "description": "Optional transparency log directory to audit inclusion against.",
                        },
                        "expected_prompt_hash": {
                            "type": "string",
                            "description": "Optional expected system prompt SHA-256 hash to verify against.",
                        },
                        "trusted_pubkeys": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                            "description": "Optional map of agent ID to Ed25519 public key hex. The receipt must be signed with the key listed for its agent.",
                        },
                    },
                },
            },
            {
                "name": "witness_export_proof",
                "description": "Export a cryptographic selective disclosure proof bundle for a specific deliberation step, proving inclusion in the signed Merkle root without disclosing other steps.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "step_index": {
                            "type": "integer",
                            "description": "Zero-based index of the step to selectively disclose.",
                        },
                        "receipt_file": {
                            "type": "string",
                            "description": "Optional path to receipt file. Defaults to last finalized receipt.",
                        },
                        "output_file": {
                            "type": "string",
                            "description": "Optional path to save exported proof bundle JSON; must end in .json or .witness.",
                        },
                    },
                    "required": ["step_index"],
                },
            },
            {
                "name": "witness_verify_proof",
                "description": "Cryptographically verify a standalone selective disclosure proof bundle against its declared Merkle root and agent signature.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "proof_bundle": {
                            "type": "object",
                            "description": "Inline proof bundle dictionary.",
                        },
                        "proof_file": {
                            "type": "string",
                            "description": "Path to proof bundle JSON file.",
                        },
                        "trusted_pubkeys": {
                            "type": "object",
                            "description": "Optional map of agent ID to trusted Ed25519 public key hex. The bundle must be signed with the key listed for its agent; without it the signature is checked against the key the bundle names.",
                            "additionalProperties": {"type": "string"},
                        },
                    },
                },
            },
            {
                "name": "witness_log_append",
                "description": "Append a finalized WitnessReceipt into the append-only cryptographic transparency log ledger.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_file": {
                            "type": "string",
                            "description": "Optional path to receipt JSON file. Defaults to last finalized receipt.",
                        },
                        "log_dir": {
                            "type": "string",
                            "description": "Optional transparency log directory (default: current configured log dir).",
                        },
                    },
                },
            },
            {
                "name": "witness_log_checkpoint",
                "description": "Generate a cryptographically signed Signed Tree Head (STH) checkpoint of the current transparency log.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "log_dir": {
                            "type": "string",
                            "description": "Optional transparency log directory.",
                        },
                    },
                },
            },
            {
                "name": "witness_log_verify_consistency",
                "description": "Verify RFC 6962 append-only consistency between two tree sizes of the transparency log, proving history was never modified or truncated.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "old_size": {
                            "type": "integer",
                            "description": "Past tree size to verify against.",
                        },
                        "new_size": {
                            "type": "integer",
                            "description": "Newer tree size. If omitted, uses latest current tree size.",
                        },
                    },
                    "required": ["old_size"],
                },
            },
            {
                "name": "witness_attest_consensus",
                "description": "Cast an agent attestation vote (APPROVE / REJECT) towards M-of-N threshold consensus on an action trajectory Merkle root.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "merkle_root": {
                            "type": "string",
                            "description": "Target trajectory Merkle root to attest.",
                        },
                        "agent_id": {
                            "type": "string",
                            "description": "Unique identifier of the voting agent.",
                        },
                        "role": {
                            "type": "string",
                            "description": "Agent consensus role (e.g., 'auditor', 'arbiter', 'peer').",
                        },
                        "verdict": {
                            "type": "string",
                            "enum": ["APPROVE", "REJECT"],
                            "description": "Consensus vote verdict (default: APPROVE).",
                        },
                        "threshold": {
                            "type": "integer",
                            "description": "Required threshold quorum of positive votes (default: 1).",
                        },
                        "comments": {
                            "type": "string",
                            "description": "Optional rationale or audit notes.",
                        },
                    },
                    "required": ["merkle_root", "agent_id", "role"],
                },
            },
            {
                "name": "witness_generate_dossier",
                "description": "Generate an interactive, standalone dark-mode HTML forensic audit dossier for an attested deliberation trajectory.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_file": {
                            "type": "string",
                            "description": "Optional path to receipt file. Defaults to last finalized receipt.",
                        },
                        "output_file": {
                            "type": "string",
                            "description": "Output path for the HTML report file; must end in .html or .htm.",
                        },
                    },
                    "required": ["output_file"],
                },
            },
            {
                "name": "witness_redact_receipt",
                "description": "Conceal confidential thoughts, sensitive tool payloads, or PII from a receipt while preserving 100% cryptographic Merkle root verifiability.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_file": {
                            "type": "string",
                            "description": "Optional path to receipt file. Defaults to last finalized receipt.",
                        },
                        "redact_steps": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "List of step indices to selectively redact.",
                        },
                        "redact_reason": {
                            "type": "string",
                            "description": "Redaction reason or category (default: 'Confidential').",
                        },
                        "output_file": {
                            "type": "string",
                            "description": "Optional file path to persist redacted receipt JSON; must end in .json or .witness.",
                        },
                    },
                },
            },
            {
                "name": "witness_evaluate_policy",
                "description": "Audit a deliberation trajectory against enterprise governance policies (max steps, disallowed tools, required human approval, duration limits).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_file": {
                            "type": "string",
                            "description": "Optional path to receipt file. Defaults to last finalized receipt.",
                        },
                        "max_steps": {
                            "type": "integer",
                            "description": "Max allowed deliberation steps (default: 100).",
                        },
                        "disallowed_tools": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional custom list of prohibited tool names.",
                        },
                    },
                },
            },
            {
                "name": "witness_batch_anchor",
                "description": "Aggregate multiple WitnessReceipts into an Epoch Merkle Root, producing turnkey EVM calldata and Solana memo payloads for gas-efficient on-chain anchoring.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of file paths to receipt JSON files to include in epoch batch.",
                        },
                        "epoch_id": {
                            "type": "string",
                            "description": "Optional identifier for the epoch batch.",
                        },
                        "output_file": {
                            "type": "string",
                            "description": "Optional path to save epoch batch receipt JSON; must end in .json or .witness.",
                        },
                    },
                    "required": ["receipt_files"],
                },
            },
            {
                "name": "witness_anchor_multichain",
                "description": "Generate cross-chain anchor transaction payloads across Solana Anchor state programs (with PDA derivation) and EVM L1/L2 contracts.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_file": {
                            "type": "string",
                            "description": "Optional path to receipt file. Defaults to last finalized receipt.",
                        },
                        "merkle_root": {
                            "type": "string",
                            "description": "Optional direct 32-byte Merkle root hex string.",
                        },
                        "identifier": {
                            "type": "string",
                            "description": "Identifier for epoch or session (default: 'epoch-default').",
                        },
                        "chains": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Chains to generate anchor payloads for (e.g. ['solana', 'base', 'arbitrum']).",
                        },
                        "quorum_threshold": {
                            "type": "integer",
                            "description": "Threshold number of chains required for cross-chain quorum (default: 2).",
                        },
                    },
                },
            },
            {
                "name": "witness_session_stream",
                "description": "Append an action to an incremental streaming action session, computing dynamic rolling Merkle frontier roots with O(1) amortized cost.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Unique session identifier.",
                        },
                        "action": {
                            "type": "string",
                            "enum": ["append", "status"],
                            "description": "Action to perform (default: 'append').",
                        },
                        "step_type": {
                            "type": "string",
                            "enum": ["observation", "thought", "tool_call", "tool_result", "decision"],
                            "description": "Type of step to append.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Content of the step.",
                        },
                        "metadata": {
                            "type": "object",
                            "description": "Optional step metadata.",
                        },
                    },
                    "required": ["session_id"],
                },
            },
            {
                "name": "witness_audit_compliance",
                "description": "Perform automated compliance and anomaly evaluation (velocity bursts, cumulative asset value limits, authority drift, timestamp skews).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_file": {
                            "type": "string",
                            "description": "Optional path to receipt file. Defaults to last finalized receipt.",
                        },
                        "max_velocity_per_min": {
                            "type": "number",
                            "description": "Maximum allowed action steps per minute (default: 60.0).",
                        },
                        "max_cumulative_value": {
                            "type": "number",
                            "description": "Maximum cumulative financial asset transfer limit (default: 10000.0).",
                        },
                        "expected_authority": {
                            "type": "string",
                            "description": "Expected agent public key or authority identifier.",
                        },
                    },
                },
            },
            {
                "name": "witness_issue_credential",
                "description": "Issue a W3C-compliant Verifiable Agent Credential binding agent DID, capability boundary, allowed models, and sponsor identity.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "agent_id": {"type": "string", "description": "Agent identifier string."},
                        "agent_pubkey": {"type": "string", "description": "Agent public key in hex (defaults to server signer pubkey)."},
                        "roles": {"type": "array", "items": {"type": "string"}, "description": "Delegated role names."},
                        "capabilities": {"type": "array", "items": {"type": "string"}, "description": "Authorized capability strings or tools."},
                        "allowed_models": {"type": "array", "items": {"type": "string"}, "description": "Allowed LLM model identifiers."},
                        "max_financial_limit": {"type": "number", "description": "Maximum authorized financial asset transfer ceiling."},
                        "sponsor_identity": {"type": "string", "description": "Human or organizational sponsor identifier."},
                        "validity_days": {"type": "integer", "description": "Credential validity period in days (default: 30)."},
                    },
                    "required": ["agent_id"],
                },
            },
            {
                "name": "witness_verify_credential",
                "description": "Cryptographically verify a Verifiable Agent Credential for expiration, issuer authenticity, and integrity.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "credential": {"type": "object", "description": "Verifiable Agent Credential object to verify."},
                        "trusted_issuer_did": {"type": "string", "description": "Optional trusted issuer DID string."},
                    },
                    "required": ["credential"],
                },
            },
            {
                "name": "witness_generate_zk_attestation",
                "description": "Generate a succinct zero-knowledge attestation proving trajectory compliance (step limits, latency ceiling, model/tool membership) without leaking sensitive prompt/output tokens.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_file": {"type": "string", "description": "Optional path to receipt JSON file."},
                        "max_steps": {"type": "integer", "description": "Maximum steps constraint to prove."},
                        "max_duration_ms": {"type": "number", "description": "Maximum duration in ms to prove."},
                        "allowed_tools": {"type": "array", "items": {"type": "string"}, "description": "Whitelist of authorized tools."},
                        "allowed_models": {"type": "array", "items": {"type": "string"}, "description": "Whitelist of authorized model IDs."},
                        "max_financial_spend": {"type": "number", "description": "Ceiling on cumulative financial value."},
                    },
                },
            },
            {
                "name": "witness_verify_zk_attestation",
                "description": "Mathematically verify a zero-knowledge constraint attestation proof against claimed bounds without trajectory inspection.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "proof": {"type": "object", "description": "ZKAttestationProof dictionary object."},
                        "max_steps": {"type": "integer", "description": "Claimed maximum steps."},
                        "max_duration_ms": {"type": "number", "description": "Claimed maximum duration ms."},
                        "allowed_tools": {"type": "array", "items": {"type": "string"}, "description": "Claimed allowed tools."},
                        "allowed_models": {"type": "array", "items": {"type": "string"}, "description": "Claimed allowed models."},
                        "max_financial_spend": {"type": "number", "description": "Claimed maximum financial spend."},
                        "expected_merkle_root": {"type": "string", "description": "Optional expected Merkle root."},
                    },
                    "required": ["proof"],
                },
            },
            {
                "name": "witness_check_revocation",
                "description": "Query the cryptographic revocation registry to verify that an agent public key, credential, or session is active and unrevoked.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "target_identifier": {"type": "string", "description": "Agent public key, credential ID, or session ID."},
                        "target_type": {"type": "string", "description": "Target type: AGENT_PUBKEY, CREDENTIAL_ID, or SESSION_ID (default: AGENT_PUBKEY)."},
                        "revoke_now": {"type": "boolean", "description": "Whether to trigger immediate revocation (emergency kill-switch)."},
                        "reason": {"type": "string", "description": "Revocation reason if revoke_now is true."},
                    },
                    "required": ["target_identifier"],
                },
            },
            {
                "name": "witness_delegate_capability",
                "description": "Issue and cryptographically sign a scoped delegation capability grant to a child subagent.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "child_agent_id": {"type": "string", "description": "Subagent or child agent identifier."},
                        "child_pubkey": {"type": "string", "description": "Public key in hex of the subagent."},
                        "scope": {"type": "array", "items": {"type": "string"}, "description": "Allowed tools or actions (e.g. ['web_search', 'run_test'] or ['*'])."},
                        "expires_in_seconds": {"type": "number", "description": "Grant validity duration in seconds (default: 3600.0)."},
                        "max_budget_usd": {"type": "number", "description": "Optional financial spend limit ceiling."},
                        "metadata": {"type": "object", "description": "Optional grant metadata."},
                    },
                    "required": ["child_agent_id", "child_pubkey", "scope"],
                },
            },
            {
                "name": "witness_verify_delegation_dag",
                "description": "Verify a multi-agent delegation DAG lineage, checking signatures, scopes, time validity, and budget caps.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "root_agent_id": {"type": "string", "description": "Root orchestrator agent identifier."},
                        "grants": {"type": "array", "items": {"type": "object"}, "description": "List of DelegationCapability grant objects."},
                        "receipt_file": {"type": "string", "description": "Optional receipt file to verify compliance against grants."},
                        "root_pubkey": {"type": "string", "description": "Optional hex Ed25519 key the root grant must be signed with."},
                    },
                    "required": ["root_agent_id", "grants"],
                },
            },
            {
                "name": "witness_blind_receipt",
                "description": "Mask sensitive receipt fields with cryptographic commitments and generate verifiable range proofs.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sensitive_keys": {"type": "array", "items": {"type": "string"}, "description": "Keys to blind (e.g. ['amount', 'token', 'confidence'])."},
                        "receipt_file": {"type": "string", "description": "Optional path to receipt JSON file."},
                        "range_rules": {"type": "object", "description": "Optional mapping of key to [min, max] range constraints."},
                    },
                    "required": ["sensitive_keys"],
                },
            },
            {
                "name": "witness_arbitrate_dispute",
                "description": "Arbitrate an operational dispute against agent receipts, delegation grants, and policy rules. Generates on-chain slashing payloads.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "claim_id": {"type": "string", "description": "Unique dispute claim identifier."},
                        "challenger_id": {"type": "string", "description": "Identifier of the entity filing the dispute."},
                        "target_agent_id": {"type": "string", "description": "Identifier of the agent accused of violation."},
                        "dispute_type": {"type": "string", "enum": ["unauthorized_tool", "expired_delegation", "budget_exceeded", "ungrounded_action", "tampered_receipt", "policy_violation"], "description": "Type of disputed violation."},
                        "receipt_file": {"type": "string", "description": "Optional path to receipt JSON file under dispute."},
                        "delegation_grant": {"type": "object", "description": "Optional DelegationCapability object."},
                    },
                    "required": ["claim_id", "challenger_id", "target_agent_id", "dispute_type"],
                },
            },
            {
                "name": "witness_generate_zkvm_receipt",
                "description": "Generate a zero-knowledge virtual machine (RISC Zero or SP1 zkVM) deliberation receipt binding the Merkle action root to an image ID / vkey.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_file": {"type": "string", "description": "Optional path to input .witness receipt JSON."},
                        "zkvm_system": {"type": "string", "enum": ["risc0", "sp1"], "default": "risc0", "description": "zkVM architecture: risc0 (RISC Zero) or sp1 (Succinct SP1)."},
                        "program_id": {"type": "string", "description": "Custom guest Image ID (risc0) or program vkey (sp1) hex."},
                        "policy_digest": {"type": "string", "description": "Optional custom policy digest hash evaluated inside zkVM."},
                        "authorized_actions": {"type": "array", "items": {"type": "string"}, "description": "Optional list of authorized action identifiers committed to journal."},
                    },
                },
            },
            {
                "name": "witness_verify_zkvm_receipt",
                "description": "Verify cryptographic integrity, image ID allowlist, status code, and journal bindings of a zkVM deliberation receipt.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "zkvm_receipt": {"type": "object", "description": "ZKVMReceipt dictionary."},
                        "expected_merkle_root": {"type": "string", "description": "Expected Merkle action root to match against journal."},
                        "allowed_program_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional list of allowed Image IDs / vkeys."},
                        "expected_policy_digest": {"type": "string", "description": "Optional expected policy digest."},
                    },
                    "required": ["zkvm_receipt"],
                },
            },
            {
                "name": "witness_dispatch_crosschain_attestation",
                "description": "Encode and dispatch a Merkle action receipt across blockchains using LayerZero v2 OApp or Chainlink CCIP EVM2AnyMessage.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_file": {"type": "string", "description": "Optional path to input .witness receipt JSON."},
                        "protocol": {"type": "string", "enum": ["layerzero_v2", "chainlink_ccip"], "description": "Cross-chain transport protocol."},
                        "dst_chain": {"type": "string", "description": "Destination blockchain (e.g., ethereum, arbitrum, base, optimism, polygon, solana)."},
                        "receiver_address": {"type": "string", "description": "Target verifier contract address on destination chain."},
                        "src_chain": {"type": "string", "default": "arbitrum", "description": "Originating blockchain."},
                        "gas_limit": {"type": "integer", "default": 150000, "description": "Execution gas limit on destination contract."},
                    },
                    "required": ["protocol", "dst_chain", "receiver_address"],
                },
            },
            {
                "name": "witness_estimate_crosschain_fees",
                "description": "Calculate gas overhead, protocol premiums, and USD relaying costs for LayerZero v2 and Chainlink CCIP attestation messages.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "protocol": {"type": "string", "enum": ["layerzero_v2", "chainlink_ccip"], "description": "Cross-chain messaging protocol."},
                        "dst_chain": {"type": "string", "description": "Destination blockchain name."},
                        "gas_limit": {"type": "integer", "default": 150000, "description": "Execution gas limit on destination verifier."},
                    },
                    "required": ["protocol", "dst_chain"],
                },
            },
            {
                "name": "witness_aggregate_rollup_batch",
                "description": "Aggregate multiple witness receipts into a 2nd-order Super-Merkle Rollup Batch, compressing calldata footprint by >90%.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "receipt_files": {"type": "array", "items": {"type": "string"}, "description": "List of paths to .witness receipt JSON files."},
                        "batch_id": {"type": "string", "description": "Optional unique identifier for the rollup batch."},
                    },
                    "required": ["receipt_files"],
                },
            },
            {
                "name": "witness_verify_rollup_batch",
                "description": "Verify the cryptographic signature of a RollupBatchReceipt or verify an inclusion proof of an individual receipt within the batch.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "batch_receipt": {"type": "object", "description": "RollupBatchReceipt dictionary."},
                        "inclusion_proof": {"type": "object", "description": "Optional RollupInclusionProof dictionary to verify inclusion."},
                    },
                    "required": ["batch_receipt"],
                },
            },
            {
                "name": "witness_bridge_execute_pipeline",
                "description": "Execute an end-to-end autonomous agent lifecycle pipeline integrating rollback workspace sandboxing, Solana transaction simulation, and cryptographic Merkle attestation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "agent_id": {"type": "string", "description": "Identifier of the agent executing the pipeline."},
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "step_name": {"type": "string"},
                                    "target_files": {"type": "array", "items": {"type": "string"}},
                                    "tx_simulation": {"type": "object"},
                                    "cu_limit": {"type": "integer"},
                                },
                                "required": ["step_name"],
                            },
                            "description": "Ordered list of execution steps to sandbox, simulate, and attest.",
                        },
                        "generate_zkvm": {"type": "boolean", "description": "Whether to generate a zkVM deliberation receipt (RISC Zero / SP1)."},
                        "zkvm_system": {"type": "string", "enum": ["risc0", "sp1"], "default": "risc0"},
                        "crosschain_protocol": {"type": "string", "enum": ["layerzero_v2", "chainlink_ccip"]},
                        "target_chain": {"type": "string", "description": "Target destination blockchain for attestation."},
                    },
                    "required": ["agent_id", "steps"],
                },
            },
            {
                "name": "witness_bridge_verify_pipeline",
                "description": "Verify the end-to-end cryptographic integrity, zkVM journal digest, rollback sandbox consistency, and compute budget compliance of an EndToEndExecutionReceipt.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pipeline_receipt": {"type": "object", "description": "EndToEndExecutionReceipt dictionary to audit."},
                    },
                    "required": ["pipeline_receipt"],
                },
            },
            {
                "name": "witness_bft_consensus_run",
                "description": "Execute or forensically evaluate a Byzantine Fault Tolerant (BFT) multi-agent consensus round over trajectory Merkle roots with 2f+1 quorum math, equivocation slashing, and certificate generation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "merkle_root": {"type": "string", "description": "Hex-encoded Merkle root of the deliberation trajectory."},
                        "trajectory_id": {"type": "string", "description": "Optional trajectory identifier."},
                        "validators": {"type": "object", "description": "Dictionary mapping agent_id to integer voting weight."},
                        "votes": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Array of validator votes ({agent_id, verdict, round, vote_type, comments}).",
                        },
                        "round": {"type": "integer", "description": "Consensus round number (default: 1).", "default": 1},
                    },
                    "required": ["merkle_root", "validators"],
                },
            },
            {
                "name": "witness_detect_equivocation",
                "description": "Forensically scan validator vote histories to detect Byzantine double-voting / equivocation and generate cryptographic fraud evidence.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "votes": {
                            "type": "array",
                            "items": {"type": "object"},
                            "description": "Array of BFTVote dictionaries to forensically audit for conflicting signatures.",
                        },
                    },
                    "required": ["votes"],
                },
            },
        ]

    def _resolve_receipt(self, arguments: Dict[str, Any]) -> Optional[WitnessReceipt]:
        if "receipt" in arguments and isinstance(arguments["receipt"], dict):
            return WitnessReceipt.from_dict(arguments["receipt"])
        elif "receipt_file" in arguments and arguments["receipt_file"]:
            p = Path(arguments["receipt_file"])
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                return WitnessReceipt.from_dict(data)
        return self.last_receipt

    def handle_call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if tool_name == "witness_record_action":
                step_type = StepType(arguments["step_type"])
                content = str(arguments["content"])
                metadata = arguments.get("metadata") or {}
                step = self.engine.record_step(step_type=step_type, content=content, metadata=metadata)
                return {
                    "status": "recorded",
                    "step_index": step.index,
                    "step_type": step.step_type.value,
                    "timestamp": step.timestamp,
                    "current_total_steps": len(self.engine.steps),
                }

            elif tool_name == "witness_finalize_receipt":
                out_file = arguments.get("output_file")
                p = _output_path(out_file, _JSON_SUFFIXES) if out_file else None
                receipt = self.engine.finalize_receipt()
                self.last_receipt = receipt

                if p is not None:
                    _write_output(p, json.dumps(receipt.to_dict(), indent=2))

                return {
                    "status": "finalized",
                    "merkle_root": receipt.merkle_root,
                    "step_count": receipt.step_count,
                    "agent_id": receipt.agent_id,
                    "agent_pubkey": receipt.agent_pubkey,
                    "model_id": receipt.model_id,
                    "system_prompt_hash": receipt.system_prompt_hash,
                    "signature": receipt.signature,
                    "receipt": receipt.to_dict(),
                }

            elif tool_name == "witness_audit_trajectory":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available to audit. Provide receipt, receipt_file, or finalize an active session."}

                log_dir = arguments.get("log_dir")
                log_instance = TransparencyLog(log_dir=log_dir) if log_dir else None
                trusted_pubkeys = arguments.get("trusted_pubkeys")
                if trusted_pubkeys is not None and not (
                    isinstance(trusted_pubkeys, dict)
                    and all(isinstance(k, str) and isinstance(v, str) for k, v in trusted_pubkeys.items())
                ):
                    return {"error": "trusted_pubkeys must map agent IDs to public key hex strings."}
                report = verify_trajectory_integrity(
                    receipt=receipt,
                    # Trusted keys decide who signed; the server's own signer would override them.
                    signer=None if trusted_pubkeys is not None else self.signer,
                    transparency_log=log_instance,
                    expected_prompt_hash=arguments.get("expected_prompt_hash"),
                    trusted_pubkeys=trusted_pubkeys,
                )
                return report.to_dict()

            elif tool_name == "witness_export_proof":
                step_idx = int(arguments["step_index"])
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available to export proof. Finalize a session or provide receipt_file."}

                out_file = arguments.get("output_file")
                p = _output_path(out_file, _JSON_SUFFIXES) if out_file else None
                bundle = export_proof_bundle(receipt, step_idx)
                if p is not None:
                    _write_output(p, json.dumps(bundle.to_dict(), indent=2))

                return {
                    "status": "exported",
                    "step_index": step_idx,
                    "disclosed_step_index": step_idx,
                    "merkle_root": bundle.merkle_root,
                    "proof_bundle": bundle.to_dict(),
                }

            elif tool_name == "witness_verify_proof":
                bundle_data = None
                if "proof_bundle" in arguments and isinstance(arguments["proof_bundle"], dict):
                    bundle_data = arguments["proof_bundle"]
                elif "proof_file" in arguments and arguments["proof_file"]:
                    p = Path(arguments["proof_file"])
                    if p.exists():
                        bundle_data = json.loads(p.read_text(encoding="utf-8"))

                if not bundle_data:
                    return {"error": "Must provide proof_bundle or valid proof_file."}

                trusted_pubkeys = arguments.get("trusted_pubkeys")
                if trusted_pubkeys is not None and not (
                    isinstance(trusted_pubkeys, dict)
                    and all(isinstance(k, str) and isinstance(v, str) for k, v in trusted_pubkeys.items())
                ):
                    return {"error": "trusted_pubkeys must map agent IDs to public key hex strings."}
                is_valid, reason, note = check_proof_bundle(bundle_data, trusted_pubkeys=trusted_pubkeys)
                disclosed = bundle_data.get("disclosed_step", {})
                return {
                    "is_valid": is_valid,
                    "reason": reason,
                    "note": note,
                    "merkle_root": bundle_data.get("merkle_root"),
                    "disclosed_step": disclosed,
                    "disclosed_step_index": disclosed.get("index", 0),
                }

            elif tool_name == "witness_log_append":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available to append to log. Finalize a session or provide receipt_file."}

                log_dir = arguments.get("log_dir")
                log_target = TransparencyLog(log_dir=log_dir, signer=self.signer) if log_dir else self.log

                record = log_target.append_receipt(receipt)
                return {
                    "status": "appended",
                    "log_index": record.log_index,
                    "entry_hash": record.entry_hash,
                    "log_tree_size": log_target.tree_size,
                    "log_root": log_target.get_root(),
                }

            elif tool_name == "witness_log_checkpoint":
                log_dir = arguments.get("log_dir")
                log_target = TransparencyLog(log_dir=log_dir, signer=self.signer) if log_dir else self.log
                cp = log_target.create_checkpoint()
                return {
                    "status": "checkpoint_created",
                    "tree_size": cp.tree_size,
                    "log_root": cp.log_root,
                    "signer_pubkey": cp.signer_pubkey,
                    "signature": cp.signature,
                    "timestamp": cp.timestamp,
                }

            elif tool_name == "witness_log_verify_consistency":
                old_size = int(arguments["old_size"])
                new_size = arguments.get("new_size")
                proof = self.log.get_consistency_proof(old_size, new_size)
                is_consistent, reason = TransparencyLog.verify_consistency_proof(proof)
                return {
                    "is_consistent": is_consistent,
                    "reason": reason,
                    "old_size": proof.old_size,
                    "new_size": proof.new_size,
                    "old_root": proof.old_root,
                    "new_root": proof.new_root,
                }

            elif tool_name == "witness_attest_consensus":
                root = str(arguments["merkle_root"])
                agent_id = str(arguments["agent_id"])
                role = str(arguments["role"])
                verdict = str(arguments.get("verdict", "APPROVE"))
                threshold = int(arguments.get("threshold", 1))
                comments = str(arguments.get("comments", ""))

                if root not in self.active_consensus:
                    self.active_consensus[root] = MultiAgentConsensusEngine(
                        trajectory_id=f"traj_{root[:8]}",
                        merkle_root=root,
                        step_count=1,
                        threshold=threshold,
                    )

                engine = self.active_consensus[root]
                signer = AgentSigner()

                attestation = engine.add_attestation(
                    signer=signer,
                    agent_id=agent_id,
                    model_id="agent-model",
                    role=role,
                    verdict=verdict,
                    comments=comments,
                )

                consensus_receipt = engine.finalize()
                is_satisfied, report = verify_consensus_receipt(consensus_receipt, signers={agent_id: signer})

                return {
                    "status": "attestation_recorded",
                    "merkle_root": root,
                    "agent_id": agent_id,
                    "role": role,
                    "verdict": verdict,
                    "approved_count": report["approved_count"],
                    "threshold": report["threshold"],
                    "consensus_reached": is_satisfied,
                    "attestation": attestation.to_dict(),
                    "consensus_receipt": consensus_receipt.to_dict(),
                }

            elif tool_name == "witness_generate_dossier":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available to generate dossier. Finalize a session or provide receipt_file."}

                p = _output_path(arguments["output_file"], _HTML_SUFFIXES)
                html = render_html_report(receipt.to_dict())
                _write_output(p, html)

                return {
                    "status": "generated",
                    "output_file": str(p.resolve()),
                    "file_size_bytes": len(html),
                    "merkle_root": receipt.merkle_root,
                    "step_count": receipt.step_count,
                }

            elif tool_name == "witness_redact_receipt":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available to redact. Finalize a session or provide receipt_file."}

                redact_steps = arguments.get("redact_steps")
                reason = arguments.get("redact_reason", "Confidential / Redacted for Privacy")
                redacted_rec = RedactionEngine.redact_receipt(receipt, redact_steps=redact_steps, redact_reason=reason)

                is_valid, msg = RedactionEngine.verify_selective_disclosure(redacted_rec)

                out_file = arguments.get("output_file")
                if out_file:
                    _write_output(_output_path(out_file, _JSON_SUFFIXES), json.dumps(redacted_rec.to_dict(), indent=2))

                return {
                    "status": "redacted",
                    "merkle_root": redacted_rec.merkle_root,
                    "redacted_step_indices": redacted_rec.redacted_step_indices,
                    "is_cryptographically_valid": is_valid,
                    "verification_message": msg,
                    "receipt": redacted_rec.to_dict(),
                }

            elif tool_name == "witness_evaluate_policy":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available to evaluate policy. Finalize a session or provide receipt_file."}

                rules = [
                    MaxStepsRule(max_steps=int(arguments.get("max_steps", 100))),
                    DisallowedToolsRule(blacklisted_tools=arguments.get("disallowed_tools")),
                    RequiredApprovalRule(),
                    ExecutionDurationRule(),
                    StepRepetitionRule(),
                ]
                guard = PolicyGuard(rules=rules)
                report = guard.evaluate(receipt)

                return {
                    "is_compliant": report.is_compliant,
                    "verdict": report.verdict,
                    "total_violations": report.total_violations,
                    "rules_checked": report.rules_checked,
                    "violations": [v.to_dict() for v in report.violations],
                }

            elif tool_name == "witness_batch_anchor":
                files = arguments.get("receipt_files", [])
                if not files:
                    return {"error": "Must provide list of receipt_files"}

                engine = BatchAnchorEngine(epoch_id=arguments.get("epoch_id"))
                for fpath in files:
                    data = json.loads(Path(fpath).read_text(encoding="utf-8"))
                    engine.add_receipt(data)

                batch_receipt, proofs = engine.build_batch()

                out_file = arguments.get("output_file")
                if out_file:
                    _write_output(_output_path(out_file, _JSON_SUFFIXES), json.dumps(batch_receipt.to_dict(), indent=2))

                return {
                    "status": "anchored",
                    "epoch_id": batch_receipt.epoch_id,
                    "epoch_root": batch_receipt.epoch_root,
                    "receipt_count": batch_receipt.receipt_count,
                    "evm_calldata": batch_receipt.to_evm_calldata(),
                    "solana_memo": batch_receipt.to_solana_memo(),
                    "signature": batch_receipt.signature,
                }

            elif tool_name == "witness_anchor_multichain":
                merkle_root = arguments.get("merkle_root")
                if not merkle_root:
                    rec = self._resolve_receipt(arguments)
                    if rec:
                        merkle_root = rec.merkle_root
                    else:
                        return {"error": "Must provide either merkle_root or receipt_file"}

                identifier = arguments.get("identifier", "epoch-default")
                chains = arguments.get("chains")
                threshold = int(arguments.get("quorum_threshold", 2))

                bundle = self.multichain_dispatcher.create_cross_chain_bundle(
                    merkle_root=merkle_root,
                    identifier=identifier,
                    chains=chains,
                    quorum_threshold=threshold,
                )
                return {
                    "status": "cross_chain_anchored",
                    "bundle_id": bundle.bundle_id,
                    "merkle_root": bundle.merkle_root,
                    "participating_chains": bundle.participating_chains,
                    "quorum_threshold": bundle.quorum_threshold,
                    "verified": bundle.verified,
                    "anchors": bundle.anchors,
                    "signature": bundle.signature,
                }

            elif tool_name == "witness_session_stream":
                session_id = arguments["session_id"]
                action = arguments.get("action", "append")

                if session_id not in self.active_sessions:
                    self.active_sessions[session_id] = StreamingActionSession(
                        session_id=session_id,
                        agent_id=self.agent_id,
                        signer=self.signer,
                    )
                session = self.active_sessions[session_id]

                if action == "status":
                    return session.get_session_summary()

                step_type_str = arguments.get("step_type", "thought")
                step_type = StepType(step_type_str)
                content = arguments.get("content", "")
                metadata = arguments.get("metadata") or {}

                rec = session.append_step(step_type=step_type, content=content, metadata=metadata)
                return {
                    "session_id": session_id,
                    "step_index": rec.step_index,
                    "step_type": rec.step_type,
                    "leaf_hash": rec.leaf_hash,
                    "rolling_merkle_root": rec.rolling_merkle_root,
                    "time_delta_ms": rec.time_delta_ms,
                    "total_steps": len(session.steps),
                    "signature": rec.signature,
                }

            elif tool_name == "witness_audit_compliance":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available to audit. Finalize a session or provide receipt_file."}

                vel = float(arguments.get("max_velocity_per_min", 60.0))
                val_cap = float(arguments.get("max_cumulative_value", 10000.0))
                expected_auth = arguments.get("expected_authority")

                detector = ComplianceAnomalyDetector(
                    max_velocity_per_min=vel,
                    max_cumulative_value=val_cap,
                    signer=self.signer,
                )
                report = detector.audit_receipt(receipt, expected_authority=expected_auth)

                return {
                    "report_id": report.report_id,
                    "is_compliant": report.is_compliant,
                    "risk_score": report.risk_score,
                    "total_steps_checked": report.total_steps_checked,
                    "cumulative_value_tracked": report.cumulative_value_tracked,
                    "incidents_count": len(report.incidents),
                    "incidents": [inc.to_dict() for inc in report.incidents],
                    "signature": report.signature,
                }

            elif tool_name == "witness_issue_credential":
                agent_id = arguments.get("agent_id")
                agent_pubkey = arguments.get("agent_pubkey") or self.signer.pubkey_hex
                roles = arguments.get("roles")
                capabilities = arguments.get("capabilities")
                allowed_models = arguments.get("allowed_models")
                max_fin = float(arguments.get("max_financial_limit", 1000.0))
                sponsor = arguments.get("sponsor_identity", "org.devsoniclk.sponsor")
                valid_days = int(arguments.get("validity_days", 30))

                cred = self.credential_engine.issue_credential(
                    agent_id=agent_id,
                    agent_pubkey=agent_pubkey,
                    roles=roles,
                    capabilities=capabilities,
                    allowed_models=allowed_models,
                    max_financial_limit=max_fin,
                    sponsor_identity=sponsor,
                    validity_days=valid_days,
                )
                return {
                    "status": "success",
                    "credential": cred.to_dict(),
                    "credential_id": cred.id,
                    "issuer_did": cred.issuer,
                    "agent_did": cred.credential_subject.id,
                }

            elif tool_name == "witness_verify_credential":
                raw_cred = arguments.get("credential", {})
                trusted_issuer = arguments.get("trusted_issuer_did")
                report = self.credential_engine.verify_credential(
                    raw_cred,
                    trusted_issuer_did=trusted_issuer,
                )
                return report.to_dict()

            elif tool_name == "witness_generate_zk_attestation":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available. Finalize a session or provide receipt_file."}

                constraints = ZKConstraintSet(
                    max_steps=arguments.get("max_steps"),
                    max_duration_ms=arguments.get("max_duration_ms"),
                    allowed_tools=arguments.get("allowed_tools"),
                    allowed_models=arguments.get("allowed_models"),
                    max_financial_spend=arguments.get("max_financial_spend"),
                )
                proof = self.zk_engine.generate_attestation(receipt, constraints)
                return {
                    "status": "success",
                    "proof": proof.to_dict(),
                    "proof_id": proof.proof_id,
                    "merkle_root": proof.receipt_merkle_root,
                    "fiat_shamir_challenge": proof.fiat_shamir_challenge,
                }

            elif tool_name == "witness_verify_zk_attestation":
                proof_data = arguments.get("proof", {})
                claimed = ZKConstraintSet(
                    max_steps=arguments.get("max_steps"),
                    max_duration_ms=arguments.get("max_duration_ms"),
                    allowed_tools=arguments.get("allowed_tools"),
                    allowed_models=arguments.get("allowed_models"),
                    max_financial_spend=arguments.get("max_financial_spend"),
                )
                expected_root = arguments.get("expected_merkle_root")
                report = self.zk_engine.verify_attestation(proof_data, claimed, expected_merkle_root=expected_root)
                return report.to_dict()

            elif tool_name == "witness_check_revocation":
                target = arguments.get("target_identifier")
                if not target:
                    return {"error": "target_identifier is required"}

                revoke_now = arguments.get("revoke_now", False)
                if revoke_now:
                    reason = arguments.get("reason", RevocationReason.OPERATOR_KILL_SWITCH)
                    target_type = arguments.get("target_type", "AGENT_PUBKEY")
                    entry = self.revocation_registry.revoke(
                        target_identifier=target,
                        target_type=target_type,
                        reason=reason,
                    )
                    return {
                        "status": "revoked",
                        "revocation_entry": entry.to_dict(),
                        "revocation_root": self.revocation_registry.get_revocation_root(),
                    }

                is_rev, entry = self.revocation_registry.is_revoked(target)
                attestation = self.revocation_registry.attest_non_revocation(target)
                return {
                    "target_identifier": target,
                    "is_revoked": is_rev,
                    "revocation_entry": entry.to_dict() if entry else None,
                    "non_revocation_attestation": attestation.to_dict(),
                    "revocation_root": self.revocation_registry.get_revocation_root(),
                }

            elif tool_name == "witness_delegate_capability":
                child_id = arguments["child_agent_id"]
                child_pk = arguments["child_pubkey"]
                scope = arguments["scope"]
                exp = float(arguments.get("expires_in_seconds", 3600.0))
                max_b = float(arguments["max_budget_usd"]) if "max_budget_usd" in arguments and arguments["max_budget_usd"] is not None else None
                meta = arguments.get("metadata")

                grant = create_delegation_grant(
                    parent_signer=self.signer,
                    parent_agent_id=self.agent_id,
                    child_agent_id=child_id,
                    child_pubkey=child_pk,
                    scope=scope,
                    expires_in_seconds=exp,
                    max_budget_usd=max_b,
                    metadata=meta,
                )
                return {
                    "status": "success",
                    "grant": grant.to_dict(),
                    "grant_id": grant.grant_id,
                    "parent_pubkey": grant.parent_pubkey,
                    "signature": grant.parent_signature,
                }

            elif tool_name == "witness_verify_delegation_dag":
                root_id = arguments["root_agent_id"]
                raw_grants = arguments["grants"]
                grants = [DelegationCapability.from_dict(g) for g in raw_grants]
                receipts = None
                receipt = self._resolve_receipt(arguments)
                if receipt:
                    receipts = [receipt]

                report = DelegationDAGVerifier.verify_lineage(
                    root_agent_id=root_id,
                    grants=grants,
                    action_receipts=receipts,
                    parent_signers={self.agent_id: self.signer},
                    root_pubkey=arguments.get("root_pubkey"),
                )
                return report.to_dict()

            elif tool_name == "witness_blind_receipt":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available. Finalize a session or provide receipt_file."}
                sensitive_keys = arguments["sensitive_keys"]
                raw_rules = arguments.get("range_rules") or {}
                range_rules = {k: (float(v[0]), float(v[1])) for k, v in raw_rules.items()}
                blinded, private_salts = BlindedAttestationEngine.blind_receipt(
                    receipt=receipt,
                    sensitive_keys=sensitive_keys,
                    range_rules=range_rules,
                )
                return {
                    "status": "success",
                    "blinded_receipt": blinded.to_dict(),
                    "commitments_count": len(blinded.commitments),
                    "range_proofs_count": len(blinded.range_proofs),
                    "merkle_root": blinded.merkle_root,
                    "private_salts": private_salts,
                }

            elif tool_name == "witness_arbitrate_dispute":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available. Finalize a session or provide receipt_file."}
                claim_id = arguments["claim_id"]
                challenger_id = arguments["challenger_id"]
                target_agent_id = arguments["target_agent_id"]
                dispute_type_str = arguments["dispute_type"]
                dtype = DisputeType(dispute_type_str)
                raw_grant = arguments.get("delegation_grant")
                grant = DelegationCapability.from_dict(raw_grant) if raw_grant else None

                claim = DisputeClaim(
                    claim_id=claim_id,
                    challenger_id=challenger_id,
                    target_agent_id=target_agent_id,
                    receipt=receipt,
                    dispute_type=dtype,
                )
                res = ArbitrationEngine.arbitrate(claim, delegation_grant=grant)
                return res.to_dict()

            elif tool_name == "witness_generate_zkvm_receipt":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available. Finalize a session or provide receipt_file."}
                zk_sys = arguments.get("zkvm_system", "risc0")
                prog_id = arguments.get("program_id")
                pol_dig = arguments.get("policy_digest")
                auth_actions = arguments.get("authorized_actions")
                zk_rcpt = ZKVMDeliberationEngine.generate_receipt(
                    receipt=receipt,
                    zkvm_system=zk_sys,
                    policy_digest=pol_dig,
                    authorized_actions=auth_actions,
                    program_id=prog_id,
                )
                return {
                    "status": "success",
                    "zkvm_receipt": zk_rcpt.to_dict(),
                    "receipt_id": zk_rcpt.receipt_id,
                    "zkvm_system": zk_rcpt.zkvm_system,
                    "program_id": zk_rcpt.program_id,
                    "journal_digest": zk_rcpt.journal_digest,
                    "seal_hex": zk_rcpt.seal_hex,
                }

            elif tool_name == "witness_verify_zkvm_receipt":
                raw_rcpt = arguments["zkvm_receipt"]
                zk_rcpt = ZKVMReceipt(**raw_rcpt) if isinstance(raw_rcpt, dict) else raw_rcpt
                exp_root = arguments.get("expected_merkle_root")
                allowed_progs = arguments.get("allowed_program_ids")
                exp_policy = arguments.get("expected_policy_digest")
                report = ZKVMDeliberationEngine.verify_receipt(
                    zkvm_receipt=zk_rcpt,
                    expected_merkle_root=exp_root,
                    allowed_program_ids=allowed_progs,
                    expected_policy_digest=exp_policy,
                )
                return report.to_dict()

            elif tool_name == "witness_dispatch_crosschain_attestation":
                receipt = self._resolve_receipt(arguments)
                if not receipt:
                    return {"error": "No receipt available. Finalize a session or provide receipt_file."}
                proto = arguments["protocol"]
                dst_ch = arguments["dst_chain"]
                recv = arguments["receiver_address"]
                src_ch = arguments.get("src_chain", "arbitrum")
                gas_lim = int(arguments.get("gas_limit", 150000))
                disp = CrossChainAttestationDispatcher.dispatch(
                    receipt=receipt,
                    protocol=proto,
                    dst_chain=dst_ch,
                    receiver_address=recv,
                    src_chain=src_ch,
                    gas_limit=gas_lim,
                )
                return {
                    "status": "dispatched",
                    "dispatch_record": disp.to_dict(),
                    "dispatch_id": disp.dispatch_id,
                    "protocol": disp.protocol,
                    "message_guid_or_id": disp.message_guid_or_id,
                    "estimated_fee_usd": disp.estimated_fee_usd,
                }

            elif tool_name == "witness_estimate_crosschain_fees":
                proto = arguments["protocol"]
                dst_ch = arguments["dst_chain"]
                gas_lim = int(arguments.get("gas_limit", 150000))
                est = CrossChainAttestationDispatcher.estimate_fees(
                    protocol=proto,
                    dst_chain=dst_ch,
                    gas_limit=gas_lim,
                )
                return est

            elif tool_name == "witness_aggregate_rollup_batch":
                files = arguments["receipt_files"]
                receipts: List[WitnessReceipt] = []
                for fpath in files:
                    p = Path(fpath)
                    if not p.exists():
                        return {"error": f"Receipt file not found: {fpath}"}
                    data = json.loads(p.read_text(encoding="utf-8"))
                    receipts.append(WitnessReceipt.from_dict(data))
                b_id = arguments.get("batch_id")
                batch_rcpt, _ = RollupBatchAggregator.aggregate(
                    receipts=receipts,
                    batch_signer=self.signer,
                    batch_id=b_id,
                )
                return {
                    "status": "success",
                    "batch_receipt": batch_rcpt.to_dict(),
                    "batch_id": batch_rcpt.batch_id,
                    "super_merkle_root": batch_rcpt.super_merkle_root,
                    "receipt_count": batch_rcpt.receipt_count,
                    "compression_ratio": batch_rcpt.calldata_compression_ratio,
                }

            elif tool_name == "witness_verify_rollup_batch":
                raw_batch = arguments["batch_receipt"]
                batch = RollupBatchReceipt(**raw_batch) if isinstance(raw_batch, dict) else raw_batch
                batch_sig_ok = RollupBatchAggregator.verify_batch_receipt(batch)
                incl_proof_ok = True
                if "inclusion_proof" in arguments and arguments["inclusion_proof"]:
                    raw_proof = arguments["inclusion_proof"]
                    proof = RollupInclusionProof(**raw_proof) if isinstance(raw_proof, dict) else raw_proof
                    incl_proof_ok = RollupBatchAggregator.verify_inclusion_proof(proof, batch=batch)
                return {
                    "is_valid": batch_sig_ok and incl_proof_ok,
                    "batch_signature_valid": batch_sig_ok,
                    "inclusion_proof_valid": incl_proof_ok,
                    "super_merkle_root": batch.super_merkle_root,
                    "receipt_count": batch.receipt_count,
                }

            elif tool_name == "witness_bridge_execute_pipeline":
                from .bridge import AgentLifecycleBridge
                agent_id = arguments.get("agent_id", "agent-bridge-mcp")
                steps_data = arguments.get("steps", [])
                generate_zkvm = arguments.get("generate_zkvm", False)
                zkvm_system = arguments.get("zkvm_system", "risc0")
                crosschain_protocol = arguments.get("crosschain_protocol")
                target_chain = arguments.get("target_chain")

                bridge = AgentLifecycleBridge(agent_id=agent_id, signer=self.signer)
                for s in steps_data:
                    step_name = s.get("step_name", "unnamed_step")
                    target_files = s.get("target_files")
                    tx_sim = s.get("tx_simulation")
                    cu_limit = s.get("cu_limit")
                    bridge.execute_step(
                        step_name=step_name,
                        target_files=target_files,
                        tx_simulation_input=tx_sim,
                        cu_limit=cu_limit,
                    )

                pipeline_receipt = bridge.finalize_pipeline(
                    generate_zkvm=generate_zkvm,
                    zkvm_system=zkvm_system,
                    crosschain_protocol=crosschain_protocol,
                    target_chain=target_chain,
                )
                return pipeline_receipt.to_dict()

            elif tool_name == "witness_bridge_verify_pipeline":
                from .bridge import AgentLifecycleBridge
                receipt_dict = arguments.get("pipeline_receipt", {})
                report = AgentLifecycleBridge.verify_pipeline_receipt(receipt_dict)
                return report.to_dict()

            elif tool_name == "witness_bft_consensus_run":
                from .consensus import ByzantineConsensusEngine, BFTVoteType, verify_bft_certificate
                merkle_root = arguments["merkle_root"]
                trajectory_id = arguments.get("trajectory_id", f"traj-bft-{merkle_root[:12]}")
                validators = arguments["validators"]
                round_num = arguments.get("round", 1)
                raw_votes = arguments.get("votes", [])

                # Create ephemeral signers for validators if not provided
                signers = {v: AgentSigner() for v in validators}
                engine = ByzantineConsensusEngine(
                    trajectory_id=trajectory_id,
                    merkle_root=merkle_root,
                    validators=validators,
                    signers=signers,
                )

                if raw_votes:
                    for v in raw_votes:
                        aid = v.get("agent_id")
                        if aid not in signers:
                            signers[aid] = AgentSigner()
                        signer = signers[aid]
                        v_type = v.get("vote_type", "PREVOTE").upper()
                        verdict = v.get("verdict", "APPROVE")
                        root = v.get("merkle_root", merkle_root)
                        comm = v.get("comments", "")
                        r = v.get("round", round_num)

                        if v_type == "PRECOMMIT":
                            engine.cast_precommit(signer, aid, verdict=verdict, merkle_root=root, round=r, comments=comm)
                        else:
                            engine.cast_prevote(signer, aid, verdict=verdict, merkle_root=root, round=r, comments=comm)
                else:
                    # Default simulate unanimous 2-phase BFT
                    for v in validators:
                        signer = signers[v]
                        engine.cast_prevote(signer, v, verdict="APPROVE", round=round_num)
                        engine.cast_precommit(signer, v, verdict="APPROVE", round=round_num)

                cert = engine.finalize(round=round_num)
                is_valid, report = verify_bft_certificate(cert, signers=signers)
                return {
                    "certificate": cert.to_dict(),
                    "verification": report,
                }

            elif tool_name == "witness_detect_equivocation":
                from .consensus import EquivocationDetector, BFTVote
                raw_votes = arguments.get("votes", [])
                votes = [BFTVote.from_dict(v) for v in raw_votes]
                detector = EquivocationDetector()
                evidence_list = detector.audit_votes(votes)
                return {
                    "total_votes_audited": len(votes),
                    "evidence_count": len(evidence_list),
                    "evidence": [e.to_dict() for e in evidence_list],
                }

            else:
                return {"error": f"Unknown tool: {tool_name}"}

        except Exception as e:
            return {"error": str(e)}

    def handle_request(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params", {})

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "agent-witness-mcp",
                        "version": "0.9.0",
                    },
                },
            }

        elif method == "notifications/initialized":
            return None

        elif method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": self.get_tool_definitions(),
                },
            }

        elif method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments", {})
            res = self.handle_call_tool(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(res, indent=2),
                        }
                    ]
                },
            }

        elif method == "ping":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {},
            }

        else:
            if req_id is not None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": f"Method not found: {method}",
                    },
                }
            return None

    def run_stdio(self) -> None:
        """Run MCP JSON-RPC 2.0 loop reading lines from stdin and emitting to stdout."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_request(req)
                if resp:
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
            except Exception as e:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {str(e)}"},
                }
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()
