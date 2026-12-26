"""Sandbox managers over the shipped egress policies."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from cogniverse_runtime.registered_agent_calls import REGISTERED_AGENTS_POLICY
from cogniverse_runtime.sandbox_manager import SandboxManager, SandboxPolicy

SHIPPED_POLICIES = Path("configs/agent_policies")


def shipped_policies(tmp_path: Path, *allowed: tuple) -> SandboxManager:
    """The production sandbox manager over a copy of the shipped policies,
    with a rule added to the registered agents' policy for each
    ``(host, port)`` of ``allowed``, as an operator adds an agent's address."""
    policy_dir = tmp_path / "agent_policies"
    shutil.copytree(SHIPPED_POLICIES, policy_dir)
    if allowed:
        path = policy_dir / f"{REGISTERED_AGENTS_POLICY}.yaml"
        policy = yaml.safe_load(path.read_text())
        policy["network_policies"]["egress"] += [
            {"host": host, "port": port, "protocol": "tcp"} for host, port in allowed
        ]
        path.write_text(yaml.safe_dump(policy))
    return SandboxManager(policy_dir=policy_dir, policy=SandboxPolicy.OPTIONAL)
