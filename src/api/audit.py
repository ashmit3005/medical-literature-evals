"""
SQLite-backed audit trail for every prediction the system makes.

Each row captures the full prediction + explanation + citation audit,
timestamped and traceable. Append-only by design — nothing is ever deleted.
"""

import json
import sqlite3
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = PROJECT_ROOT / "data" / "audit_trail.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,
    predicted_state TEXT    NOT NULL,
    confidence      REAL    NOT NULL,
    probabilities   TEXT    NOT NULL,
    escalation_risk INTEGER NOT NULL,
    escalation_reason TEXT,
    explanation_summary TEXT NOT NULL,
    physiological_reasoning TEXT NOT NULL,
    confidence_context TEXT NOT NULL,
    clinical_note   TEXT,
    citations       TEXT    NOT NULL,
    citation_audit  TEXT    NOT NULL,
    top_features    TEXT    NOT NULL,
    input_features  TEXT    NOT NULL,
    latency_ms      REAL,
    session_id      TEXT
);
"""


class AuditTrail:
    """Append-only SQLite audit log."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _init_db(self):
        conn = self._get_conn()
        conn.executescript(SCHEMA)
        conn.commit()
        log.info(f"Audit trail DB ready at {self.db_path}")

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def log_prediction(
        self,
        response: dict,
        citation_audit: dict,
        input_features: dict,
        latency_ms: float,
        session_id: Optional[str] = None,
    ) -> int:
        """Insert a prediction record. Returns the row ID."""
        conn = self._get_conn()
        explanation = response.get("explanation", {})

        row = conn.execute(
            """
            INSERT INTO predictions (
                timestamp, predicted_state, confidence, probabilities,
                escalation_risk, escalation_reason,
                explanation_summary, physiological_reasoning,
                confidence_context, clinical_note, citations,
                citation_audit, top_features, input_features,
                latency_ms, session_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                response.get("timestamp", datetime.now(timezone.utc).isoformat()),
                response["predicted_state"],
                response["confidence"],
                json.dumps(response["probabilities"]),
                int(response["escalation_risk"]),
                response.get("escalation_reason"),
                explanation.get("summary", ""),
                explanation.get("physiological_reasoning", ""),
                explanation.get("confidence_context", ""),
                explanation.get("clinical_note"),
                json.dumps(
                    [c if isinstance(c, dict) else c for c in explanation.get("citations", [])]
                ),
                json.dumps(citation_audit),
                json.dumps(response.get("top_features", [])),
                json.dumps(input_features),
                latency_ms,
                session_id,
            ),
        )
        conn.commit()
        row_id = row.lastrowid
        log.info(f"Audit trail: logged prediction #{row_id} ({response['predicted_state']})")
        return row_id

    def get_recent(self, limit: int = 20, session_id: Optional[str] = None) -> list[dict]:
        """Retrieve recent predictions, newest first."""
        conn = self._get_conn()
        if session_id:
            rows = conn.execute(
                "SELECT * FROM predictions WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()

        results = []
        for row in rows:
            d = dict(row)
            for json_field in ("probabilities", "citations", "citation_audit", "top_features", "input_features"):
                if d.get(json_field):
                    d[json_field] = json.loads(d[json_field])
            results.append(d)
        return results

    def count(self, session_id: Optional[str] = None) -> int:
        conn = self._get_conn()
        if session_id:
            return conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
        return conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]

    def get_session_stats(self, session_id: str) -> dict:
        """Summary stats for a streaming session."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT predicted_state, confidence, escalation_risk FROM predictions WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()

        if not rows:
            return {"total": 0}

        states = [r["predicted_state"] for r in rows]
        return {
            "total": len(rows),
            "state_counts": {s: states.count(s) for s in set(states)},
            "avg_confidence": sum(r["confidence"] for r in rows) / len(rows),
            "escalations": sum(1 for r in rows if r["escalation_risk"]),
            "consecutive_stress_max": _max_consecutive(states, "stress"),
        }

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None


def _max_consecutive(items: list, target) -> int:
    max_run = 0
    current = 0
    for item in items:
        if item == target:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    return max_run
