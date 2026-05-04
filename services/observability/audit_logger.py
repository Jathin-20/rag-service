"""QueryAuditLogger — non-blocking JSONL logger and escalation queue."""

import json
import logging
import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class QueryAuditLogger:
    """Non-blocking JSONL logger and escalation queue manager."""

    def __init__(self, log_dir: str = "logs") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.escalation_file = self.log_dir / "escalation_queue.jsonl"

    async def log(
        self,
        query_id: str,
        query_raw: str,
        query_rewritten: str | None,
        intent: str,
        strategy_used: str,
        confidence: str,
        low_confidence_flag: bool,
        escalated: bool,
        chunks_retrieved: list[str],
        answer: str,
        latency_ms: int,
        router_latency_ms: int | None = None,
        retrieval_latency_ms: int | None = None,
        llm_latency_ms: int | None = None,
        session_id: str | None = None,
        tenant_id: str | None = None,
        user_role: str | None = None,
        # L-1: expanded fields for RAGAS regression detection
        top_chunks: list[dict] | None = None,
        source_locations: list[dict] | None = None,
        vision_outcome: str | None = None,
    ) -> None:
        """Fire-and-forget JSONL log with sub-stage latencies and retrieval details."""

        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query_id": query_id,
            "session_id": session_id,
            "tenant_id": tenant_id,
            "user_role": user_role,
            "query_raw": query_raw,
            "query_rewritten": query_rewritten,
            "intent": intent,
            "strategy_used": strategy_used,
            "chunks_retrieved": chunks_retrieved,
            "answer": answer,
            "confidence": confidence,
            "low_confidence_flag": low_confidence_flag,
            "escalated": escalated,
            "latency_ms": latency_ms,
            "router_latency_ms": router_latency_ms,
            "retrieval_latency_ms": retrieval_latency_ms,
            "llm_latency_ms": llm_latency_ms,
            # L-1: retrieval details for offline RAGAS analysis
            "top_chunks": top_chunks,
            "source_locations": source_locations,
            "vision_outcome": vision_outcome,
        }

        # Run file I/O in a thread to prevent blocking the event loop
        asyncio.create_task(asyncio.to_thread(self._write_log, log_entry))

    def _write_log(self, entry: dict[str, Any]) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        daily_log_file = self.log_dir / f"audit_log_{today}.jsonl"

        try:
            with open(daily_log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

            if entry.get("escalated"):
                with open(self.escalation_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
        except Exception as e:
            logger.error("Failed to write audit log: %s", e)
