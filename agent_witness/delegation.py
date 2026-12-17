from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set

from .models import StepType, WitnessReceipt
from .signer import AgentSigner, verify_signature


@dataclass
class DelegationCapability:
    grant_id: str
    parent_agent_id: str
    parent_pubkey: str
    child_agent_id: str
    child_pubkey: str
    scope: List[str]  # e.g. ["web_search", "run_test"] or ["*"]
    expires_at: float  # Unix timestamp in seconds
    created_at: float  # Unix timestamp in seconds
    max_budget_usd: Optional[float] = None
    parent_signature: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DelegationCapability":
        return cls(**data)

    def canonical_digest(self) -> str:
        """Computes SHA-256 digest of canonical fields excluding parent_signature."""
        payload = {
            "grant_id": self.grant_id,
            "parent_agent_id": self.parent_agent_id,
            "parent_pubkey": self.parent_pubkey,
            "child_agent_id": self.child_agent_id,
            "child_pubkey": self.child_pubkey,
            "scope": sorted(self.scope),
            "expires_at": float(self.expires_at),
            "created_at": float(self.created_at),
            "max_budget_usd": float(self.max_budget_usd) if self.max_budget_usd is not None else None,
            "metadata": self.metadata,
        }
        canonical_str = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical_str.encode("utf-8")).hexdigest()


def create_delegation_grant(
    parent_signer: AgentSigner,
    parent_agent_id: str,
    child_agent_id: str,
    child_pubkey: str,
    scope: List[str],
    expires_in_seconds: float = 3600.0,
    max_budget_usd: Optional[float] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> DelegationCapability:
    now = time.time()
    raw_id = f"{parent_agent_id}:{child_agent_id}:{now}"
    grant_id = f"grant_{hashlib.sha256(raw_id.encode('utf-8')).hexdigest()[:16]}"
    grant = DelegationCapability(
        grant_id=grant_id,
        parent_agent_id=parent_agent_id,
        parent_pubkey=parent_signer.pubkey_hex,
        child_agent_id=child_agent_id,
        child_pubkey=child_pubkey,
        scope=scope,
        expires_at=now + expires_in_seconds,
        created_at=now,
        max_budget_usd=max_budget_usd,
        metadata=metadata or {},
    )
    digest = grant.canonical_digest()
    grant.parent_signature = parent_signer.sign(digest.encode("utf-8"))
    return grant


@dataclass
class DelegationLineageReport:
    is_valid: bool
    root_agent_id: str
    chain_depth: int
    nodes_verified: int
    delegated_tools: List[str]
    total_budget_allocated: float
    violations: List[str]
    audit_trail: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DelegationDAGVerifier:
    """
    Validates hierarchical multi-agent delegation chains and capability tokens.
    Guarantees that subagents act strictly within authorized scopes, durations, and budget caps.
    """

    @staticmethod
    def verify_grant_signature(grant: DelegationCapability, parent_signer: Optional[AgentSigner] = None) -> bool:
        digest = grant.canonical_digest().encode("utf-8")
        if parent_signer:
            return parent_signer.verify(digest, grant.parent_signature)
        return verify_signature(grant.parent_pubkey, digest, grant.parent_signature)

    @classmethod
    def verify_lineage(
        cls,
        root_agent_id: str,
        grants: List[DelegationCapability],
        action_receipts: Optional[List[WitnessReceipt]] = None,
        parent_signers: Optional[Dict[str, AgentSigner]] = None,
        current_time: Optional[float] = None,
        root_pubkey: Optional[str] = None,
    ) -> DelegationLineageReport:
        """Check a delegation chain from ``root_agent_id`` down, and optionally
        the receipts of the agents it authorises.

        Each grant must be signed by its parent and may only narrow what it
        received: scope, expiry and budget. Pass ``root_pubkey`` (or a signer
        for the root in ``parent_signers``) to pin the root's key; without it,
        anyone can sign a root grant naming ``root_agent_id``.

        Receipts must be signed by the key their grant was issued to.
        """
        now = current_time if current_time is not None else time.time()
        violations: List[str] = []
        audit_trail: List[str] = []
        delegated_tools: Set[str] = set()
        total_budget = 0.0

        if not grants:
            return DelegationLineageReport(
                is_valid=False,
                root_agent_id=root_agent_id,
                chain_depth=0,
                nodes_verified=0,
                delegated_tools=[],
                total_budget_allocated=0.0,
                violations=["Empty delegation grants list."],
                audit_trail=["Verification failed: No grants provided."],
            )

        # 1. Verify root grant
        first_grant = grants[0]
        if first_grant.parent_agent_id != root_agent_id:
            violations.append(
                f"Root grant parent_agent_id '{first_grant.parent_agent_id}' != expected root '{root_agent_id}'"
            )
        root_signer = parent_signers.get(root_agent_id) if parent_signers else None
        if root_pubkey is not None and first_grant.parent_pubkey != root_pubkey:
            violations.append("Root grant is not signed by the pinned root public key.")
        elif root_pubkey is None and root_signer is None:
            audit_trail.append(
                "Root public key not pinned: the chain proves consistency, not that the root issued it."
            )

        # 2. Sequential delegation chain validation
        current_scope: Optional[Set[str]] = None
        for i, grant in enumerate(grants):
            audit_trail.append(
                f"Verifying grant[{i}] {grant.grant_id}: {grant.parent_agent_id} -> {grant.child_agent_id}"
            )

            # Signature check
            signer = parent_signers.get(grant.parent_agent_id) if parent_signers else None
            if not cls.verify_grant_signature(grant, signer):
                violations.append(f"Grant {grant.grant_id} has invalid cryptographic parent signature.")

            # Expiry check
            if grant.expires_at < now:
                violations.append(f"Grant {grant.grant_id} expired at {grant.expires_at} (current {now}).")

            # Scope restriction check: child cannot escalate privileges beyond parent
            grant_scope_set = set(grant.scope)
            if current_scope is not None and "*" not in current_scope:
                escalated = grant_scope_set - current_scope
                if escalated:
                    violations.append(f"Grant {grant.grant_id} escalates unauthorized scopes: {sorted(escalated)}")
            current_scope = grant_scope_set
            delegated_tools.update(grant.scope)

            if grant.max_budget_usd is not None:
                total_budget += grant.max_budget_usd

            # Linkage check
            if i > 0:
                prev_grant = grants[i - 1]
                if grant.parent_agent_id != prev_grant.child_agent_id:
                    violations.append(
                        f"Lineage break at {i}: parent '{grant.parent_agent_id}' != previous child '{prev_grant.child_agent_id}'"
                    )
                if grant.parent_pubkey != prev_grant.child_pubkey:
                    violations.append(f"Lineage pubkey mismatch at {i}: parent_pubkey != previous child_pubkey")
                # A child grant may not outlive or outspend the grant it came from.
                if grant.expires_at > prev_grant.expires_at:
                    violations.append(
                        f"Grant {grant.grant_id} expires after its parent grant {prev_grant.grant_id}."
                    )
                if prev_grant.max_budget_usd is not None and (
                    grant.max_budget_usd is None or grant.max_budget_usd > prev_grant.max_budget_usd
                ):
                    violations.append(
                        f"Grant {grant.grant_id} budget exceeds its parent grant's ${prev_grant.max_budget_usd:.2f}."
                    )

        # 3. Action receipt compliance check
        if action_receipts:
            from .receipt import WitnessEngine  # local import: receipt imports models too

            grant_by_child = {g.child_agent_id: g for g in grants}
            for r_idx, receipt in enumerate(action_receipts):
                target_grant = grant_by_child.get(receipt.agent_id)
                if not target_grant:
                    violations.append(f"Receipt[{r_idx}] agent '{receipt.agent_id}' has no active delegation grant.")
                    continue
                # The agent id is just a label; the grant was issued to a key.
                if receipt.agent_pubkey != target_grant.child_pubkey:
                    violations.append(
                        f"Receipt[{r_idx}] is not signed by the key grant {target_grant.grant_id} was issued to."
                    )
                    continue
                if not WitnessEngine.verify_receipt(receipt):
                    violations.append(f"Receipt[{r_idx}] signature or Merkle root does not verify.")
                    continue

                allowed = set(target_grant.scope)
                allow_all = "*" in allowed

                receipt_spent = 0.0
                for s_idx, step in enumerate(receipt.steps):
                    st = step.step_type if hasattr(step, "step_type") else step.get("type", step.get("step_type"))
                    if isinstance(st, str):
                        try:
                            st = StepType(st.lower())
                        except Exception:
                            pass
                    step_ts = step.timestamp if hasattr(step, "timestamp") else step.get("timestamp", 0.0)
                    step_content = step.content if hasattr(step, "content") else step.get("content", "")
                    step_meta = step.metadata if hasattr(step, "metadata") else step.get("metadata", {})

                    tool_name = ""
                    cost = 0.0
                    if isinstance(step_meta, dict):
                        tool_name = step_meta.get("tool_name", "")
                        cost = step_meta.get("cost_usd", 0.0)
                    if not tool_name and isinstance(step_content, dict):
                        tool_name = step_content.get("tool_name", "")
                        cost = cost or step_content.get("cost_usd", 0.0)
                    elif not tool_name and isinstance(step_content, str):
                        try:
                            cdata = json.loads(step_content)
                            if isinstance(cdata, dict):
                                tool_name = cdata.get("tool_name", "")
                                cost = cost or cdata.get("cost_usd", 0.0)
                        except Exception:
                            pass

                    # Check tool scope
                    if st in (StepType.TOOL_CALL, "tool_call"):
                        if not allow_all and not tool_name:
                            violations.append(
                                f"Receipt[{r_idx}] step {s_idx} is a tool call with no tool_name under a restricted scope"
                            )
                        elif not allow_all and tool_name not in allowed:
                            violations.append(
                                f"Receipt[{r_idx}] step {s_idx} called unauthorized tool '{tool_name}' (allowed: {sorted(allowed)})"
                            )
                    # Check step timestamp within grant validity
                    if step_ts < target_grant.created_at - 1.0 or step_ts > target_grant.expires_at + 1.0:
                        violations.append(
                            f"Receipt[{r_idx}] step {s_idx} timestamp {step_ts} outside grant [{target_grant.created_at}, {target_grant.expires_at}]"
                        )
                    # Check spend. A negative or non-finite cost would offset or
                    # hide real spending, so it is a violation, not a refund.
                    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
                        if cost not in (None, ""):
                            violations.append(f"Receipt[{r_idx}] step {s_idx} has a non-numeric cost_usd")
                    elif not math.isfinite(cost) or cost < 0:
                        violations.append(f"Receipt[{r_idx}] step {s_idx} has an invalid cost_usd {cost}")
                    else:
                        receipt_spent += float(cost)

                if target_grant.max_budget_usd is not None and receipt_spent > target_grant.max_budget_usd:
                    violations.append(
                        f"Receipt[{r_idx}] agent '{receipt.agent_id}' exceeded budget: spent ${receipt_spent:.2f} > max ${target_grant.max_budget_usd:.2f}"
                    )

        is_valid = len(violations) == 0
        return DelegationLineageReport(
            is_valid=is_valid,
            root_agent_id=root_agent_id,
            chain_depth=len(grants),
            nodes_verified=len(grants),
            delegated_tools=sorted(delegated_tools),
            total_budget_allocated=total_budget,
            violations=violations,
            audit_trail=audit_trail,
        )
