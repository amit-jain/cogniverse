"""Session guard for e2e CronWorkflows and the quality monitor's triggers.

Each e2e session owns a UUID token. CronWorkflows that this session suspends
carry ``cogniverse.io/e2e-suspended=<token>`` so teardown can restore exactly
those workflows, and a later run can clear stale annotations from a prior
session before touching anything else.

The quality monitor runs continuously rather than on a schedule, so a session
holds its triggers instead: ``optimization_cli`` in the runtime pod records a
hold under the session's own holder, which lapses on its own if the session
never releases it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from tests.e2e import cluster

CRON_NAMESPACE = "cogniverse"
E2E_SUSPENDED_ANNOTATION = "cogniverse.io/e2e-suspended"
RUNTIME_DEPLOYMENT = "deploy/cogniverse-runtime"
SESSION_TRIGGER_HOLD_SECONDS = 12 * 3600
_TRIGGER_HOLD_CLI_TIMEOUT_S = 300


@dataclass(frozen=True, slots=True)
class CronRestoreResult:
    """Names restored in this call, plus any cronworkflows that failed."""

    restored_names: tuple[str, ...]
    failures: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CronSuspendResult:
    """Cronworkflows owned by this session, plus any failures encountered."""

    restore_names: tuple[str, ...]
    failures: tuple[str, ...] = ()


def new_session_token() -> str:
    """Return a fresh ownership token for one e2e session."""
    return uuid.uuid4().hex


def _run_kubectl(
    args: Sequence[str], timeout: float = 30
) -> subprocess.CompletedProcess[str]:
    command = ["kubectl", "--context", cluster.KUBECTL_CONTEXT, *args]
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            f"kubectl command failed: {' '.join(command)}: {type(exc).__name__}: {exc}"
        ) from exc


def _get_cronworkflows() -> list[dict]:
    result = _run_kubectl(["get", "cronworkflows", "-n", CRON_NAMESPACE, "-o", "json"])
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        raise RuntimeError(
            f"kubectl get cronworkflows failed: rc={result.returncode} "
            f"stderr={stderr!r}"
        )
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        raise RuntimeError(
            "kubectl get cronworkflows returned rc=0 with unparseable JSON: "
            f"stderr={stderr!r} stdout={stdout!r}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            "kubectl get cronworkflows returned rc=0 with unparseable JSON: "
            f"stderr={(result.stderr or '').strip()!r} stdout={(result.stdout or '').strip()!r}"
        )
    items = payload.get("items")
    if items is None:
        return []
    if not isinstance(items, list):
        raise RuntimeError(
            "kubectl get cronworkflows returned rc=0 with unparseable JSON: "
            f"stderr={(result.stderr or '').strip()!r} stdout={(result.stdout or '').strip()!r}"
        )
    return items


def _item_name(item: dict) -> str | None:
    metadata = item.get("metadata") or {}
    name = metadata.get("name")
    return name if isinstance(name, str) else None


def _item_annotation(item: dict) -> str | None:
    metadata = item.get("metadata") or {}
    annotations = metadata.get("annotations") or {}
    annotation = annotations.get(E2E_SUSPENDED_ANNOTATION)
    return annotation if isinstance(annotation, str) else None


def _item_suspended(item: dict) -> bool:
    spec = item.get("spec") or {}
    return bool(spec.get("suspend"))


def _cron_map() -> dict[str, dict]:
    return {
        name: item
        for item in _get_cronworkflows()
        if (name := _item_name(item)) is not None
    }


def _unique_names(names: Iterable[str]) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return tuple(ordered)


def _patch_suspend(name: str, suspend: bool) -> subprocess.CompletedProcess[str]:
    patch = '{"spec":{"suspend":true}}' if suspend else '{"spec":{"suspend":false}}'
    return _run_kubectl(
        [
            "patch",
            "cronworkflow",
            name,
            "-n",
            CRON_NAMESPACE,
            "--type",
            "merge",
            "-p",
            patch,
        ]
    )


def _annotate_session(name: str, token: str) -> subprocess.CompletedProcess[str]:
    return _run_kubectl(
        [
            "annotate",
            "cronworkflow",
            name,
            f"{E2E_SUSPENDED_ANNOTATION}={token}",
            "-n",
            CRON_NAMESPACE,
            "--overwrite",
        ]
    )


def _remove_annotation(name: str) -> subprocess.CompletedProcess[str]:
    return _run_kubectl(
        [
            "annotate",
            "cronworkflow",
            name,
            f"{E2E_SUSPENDED_ANNOTATION}-",
            "-n",
            CRON_NAMESPACE,
        ]
    )


def restore_cronworkflows(names: Sequence[str]) -> CronRestoreResult:
    """Re-enable the named CronWorkflows when this session owns their annotation."""
    requested = _unique_names(names)
    if not requested:
        return CronRestoreResult(())

    cron_map = _cron_map()
    restored: list[str] = []
    failures: list[str] = []

    for name in requested:
        item = cron_map.get(name)
        if item is None:
            failures.append(name)
            continue
        if _item_annotation(item) is None:
            continue
        patch_result = _patch_suspend(name, False)
        if patch_result.returncode != 0:
            failures.append(name)
            continue
        remove_result = _remove_annotation(name)
        if remove_result.returncode != 0:
            failures.append(name)
            continue
        restored.append(name)

    return CronRestoreResult(tuple(restored), tuple(failures))


def restore_stale_cronworkflows(current_session_token: str) -> CronRestoreResult:
    """Restore every annotated CronWorkflow from a previous session."""
    cron_map = _cron_map()
    stale_names = [
        name
        for name, item in cron_map.items()
        if (annotation := _item_annotation(item)) is not None
        and annotation != current_session_token
    ]
    return restore_cronworkflows(stale_names)


def suspend_cronworkflows_for_session(
    current_session_token: str,
) -> CronSuspendResult:
    """Annotate and suspend every CronWorkflow this session now owns."""
    cron_map = _cron_map()
    restore_names: list[str] = []
    failures: list[str] = []
    seen: set[str] = set()

    for name, item in cron_map.items():
        annotation = _item_annotation(item)
        suspended = _item_suspended(item)

        if annotation == current_session_token:
            if name not in seen:
                restore_names.append(name)
                seen.add(name)
            if suspended:
                continue
            patch_result = _patch_suspend(name, True)
            if patch_result.returncode != 0:
                failures.append(name)
            continue

        if annotation is not None:
            continue

        if suspended:
            continue

        annotate_result = _annotate_session(name, current_session_token)
        if annotate_result.returncode != 0:
            failures.append(name)
            continue

        if name not in seen:
            restore_names.append(name)
            seen.add(name)

        patch_result = _patch_suspend(name, True)
        if patch_result.returncode != 0:
            failures.append(name)

    return CronSuspendResult(tuple(restore_names), tuple(failures))


def _trigger_hold_cli(*args: str) -> dict:
    """``optimization_cli`` in the runtime pod, as an operator runs it; its
    final document."""
    result = _run_kubectl(
        [
            "exec",
            "-n",
            CRON_NAMESPACE,
            RUNTIME_DEPLOYMENT,
            "-c",
            "runtime",
            "--",
            "python",
            "-m",
            "cogniverse_runtime.optimization_cli",
            *args,
        ],
        timeout=_TRIGGER_HOLD_CLI_TIMEOUT_S,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"optimization_cli {' '.join(args)} failed: rc={result.returncode} "
            f"stderr={(result.stderr or '').strip()[-1500:]!r}"
        )
    return json.loads(result.stdout)


def hold_quality_triggers(holder: str, seconds: int) -> dict:
    """Hold the quality monitor's triggers for ``holder`` over the next
    ``seconds``; the CLI's document, which reads the hold back."""
    document = _trigger_hold_cli(
        "--mode",
        "hold-quality-triggers",
        "--holder",
        holder,
        "--hold-seconds",
        str(seconds),
    )
    held = {"holder": holder, "until": document.get("until")}
    if document.get("status") != "success" or held not in document.get("holds", []):
        raise RuntimeError(f"the hold of {holder} does not stand: {document}")
    return document


def release_quality_triggers(holder: str) -> dict:
    """Release ``holder``'s hold on the quality monitor's triggers."""
    document = _trigger_hold_cli(
        "--mode", "release-quality-triggers", "--holder", holder
    )
    if document.get("status") != "success" or any(
        hold.get("holder") == holder for hold in document.get("holds", [])
    ):
        raise RuntimeError(f"the hold of {holder} still stands: {document}")
    return document


def session_trigger_holder(token: str) -> str:
    return f"e2e-session-{token}"


_CRON_SESSION_TOKEN: str | None = None


def _cron_session_token() -> str:
    global _CRON_SESSION_TOKEN
    if _CRON_SESSION_TOKEN is None:
        _CRON_SESSION_TOKEN = new_session_token()
    return _CRON_SESSION_TOKEN


def _restore_stale_cronworkflows():
    if _CRON_SESSION_TOKEN is None:
        return CronRestoreResult(())
    return restore_stale_cronworkflows(_CRON_SESSION_TOKEN)


def _suspend_cronworkflows_for_session() -> CronSuspendResult:
    return suspend_cronworkflows_for_session(_cron_session_token())


def _restore_cronworkflows(names: list[str]) -> CronRestoreResult:
    return restore_cronworkflows(names)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.e2e.cron_guard")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("restore-stale", help="restore stale CronWorkflows")
    hold = subparsers.add_parser(
        "hold-quality-triggers", help="hold the quality monitor's triggers"
    )
    hold.add_argument("--holder", required=True)
    hold.add_argument("--seconds", type=int, required=True)
    release = subparsers.add_parser(
        "release-quality-triggers", help="release a hold on its triggers"
    )
    release.add_argument("--holder", required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command in ("hold-quality-triggers", "release-quality-triggers"):
        try:
            document = (
                hold_quality_triggers(args.holder, args.seconds)
                if args.command == "hold-quality-triggers"
                else release_quality_triggers(args.holder)
            )
        except RuntimeError as exc:
            print(f"{args.command} failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(document))
        return 0

    if args.command == "restore-stale":
        result = restore_stale_cronworkflows(new_session_token())
        if result.failures:
            print(
                "restore-stale failed for: " + ", ".join(result.failures),
                file=sys.stderr,
            )
            return 1
        if result.restored_names:
            print(", ".join(result.restored_names))
        return 0

    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
