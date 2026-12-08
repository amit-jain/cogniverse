"""Send one day's slice of a tenant's question bank through the gateway.

The question-bank CronWorkflow runs this daily, so a tenant without user
traffic still records the searches and written answers the quality monitor
scores and trains on. Questions go one at a time, as a user would send them.
Exit 0 when every question was answered; 1 when any was not, or the bank
could not be read.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from typing import Any, Optional

import httpx

# Named for the module: run with ``python -m`` its __name__ is "__main__".
logger = logging.getLogger("cogniverse_runtime.question_bank_cli")

GATEWAY_ROUTE = "/agents/gateway_agent/process"
QUESTION_BANK_UPLOAD_ROUTE = "PUT /admin/tenants/{tenant_id}/question_bank"


@dataclass
class SentQuestion:
    question: str
    set: str
    status: Optional[int]
    seconds: float
    routed_to: Optional[str]
    error: Optional[str]


async def send_questions(
    client: httpx.AsyncClient,
    rows: list[dict[str, Any]],
    *,
    runtime_url: str,
    tenant_id: str,
    timeout_s: float,
) -> list[SentQuestion]:
    """Post each row's question to the gateway in turn; a failed question is
    recorded with its error and the rest are still sent."""
    sent = []
    for row in rows:
        started = time.monotonic()
        status: Optional[int] = None
        routed_to = error = None
        try:
            response = await client.post(
                f"{runtime_url.rstrip('/')}{GATEWAY_ROUTE}",
                json={
                    "agent_name": "gateway_agent",
                    "query": row["question"],
                    "context": {"tenant_id": tenant_id},
                },
                timeout=timeout_s,
            )
            status = response.status_code
            if status != 200:
                error = f"HTTP {status}: {response.text[:300]}"
            else:
                try:
                    routed_to = (response.json().get("gateway") or {}).get("routed_to")
                except ValueError:
                    error = (
                        f"HTTP 200 with a body that is not JSON: {response.text[:300]}"
                    )
        except httpx.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"
        seconds = round(time.monotonic() - started, 1)
        sent.append(
            SentQuestion(row["question"], row["set"], status, seconds, routed_to, error)
        )
        logger.info(
            "question %r (%s): %s in %.1fs",
            row["question"],
            row["set"],
            error or f"answered via {routed_to}",
            seconds,
        )
    return sent


async def run_question_bank(
    *,
    tenant_id: str,
    runtime_url: str,
    count: int,
    day: date,
    timeout_s: float,
    telemetry_provider: Any,
    client: Optional[httpx.AsyncClient] = None,
) -> dict[str, Any]:
    """Load the tenant's bank, send day ``day``'s ``count`` questions and
    return what happened to each. Bank load errors propagate."""
    from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
    from cogniverse_agents.optimizer.question_bank import (
        load_question_bank_rows,
        questions_for_day,
    )

    rows = await load_question_bank_rows(
        ArtifactManager(telemetry_provider=telemetry_provider, tenant_id=tenant_id)
    )
    chosen = questions_for_day(rows, day, count)
    owns_client = client is None
    client = client or httpx.AsyncClient()
    try:
        sent = await send_questions(
            client,
            chosen,
            runtime_url=runtime_url,
            tenant_id=tenant_id,
            timeout_s=timeout_s,
        )
    finally:
        if owns_client:
            await client.aclose()
    failed = [s for s in sent if s.error is not None]
    return {
        "tenant_id": tenant_id,
        "day": day.isoformat(),
        "bank_size": len(rows),
        "sent": len(sent),
        "answered": len(sent) - len(failed),
        "failed": [{"question": s.question, "error": s.error} for s in failed],
        "questions": [asdict(s) for s in sent],
    }


def main() -> None:
    from cogniverse_agents.optimizer.question_bank import QuestionBankError
    from cogniverse_foundation.common.tenant_utils import canonical_tenant_id
    from cogniverse_telemetry_phoenix.provider import PhoenixProvider

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--runtime-url", required=True)
    parser.add_argument("--phoenix-url", required=True, help="Phoenix HTTP endpoint")
    parser.add_argument(
        "--phoenix-grpc", required=True, help="Phoenix OTLP gRPC endpoint"
    )
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument(
        "--day",
        type=date.fromisoformat,
        default=datetime.now(timezone.utc).date(),
        help="YYYY-MM-DD whose slice is sent (default: today, UTC)",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be at least 1")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    tenant_id = canonical_tenant_id(args.tenant_id)
    provider = PhoenixProvider()
    provider.initialize(
        {
            "tenant_id": tenant_id,
            "http_endpoint": args.phoenix_url,
            "grpc_endpoint": args.phoenix_grpc,
        }
    )
    try:
        result = asyncio.run(
            run_question_bank(
                tenant_id=tenant_id,
                runtime_url=args.runtime_url,
                count=args.count,
                day=args.day,
                timeout_s=args.timeout,
                telemetry_provider=provider,
            )
        )
    except QuestionBankError as exc:
        logger.error(
            "Question bank of tenant %s not read: %s (upload one via %s)",
            tenant_id,
            exc,
            QUESTION_BANK_UPLOAD_ROUTE,
        )
        print(json.dumps(exc.to_result()))
        sys.exit(1)
    print(json.dumps(result))
    logger.info(
        "Sent %d questions for %s: %d answered, %d failed",
        result["sent"],
        result["day"],
        result["answered"],
        len(result["failed"]),
    )
    sys.exit(1 if result["failed"] else 0)


if __name__ == "__main__":
    main()
