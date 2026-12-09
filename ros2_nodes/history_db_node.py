"""
ROS 2 Node 4: history_db_node
Lightweight SQLite scan history node (ZERO Face ID, ZERO biometric embeddings, ZERO recognition overhead).
Exposes RPC Service:
  - /history/query (list / save / delete / clear manual scan records stored in neuropain_history.db)
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .middleware import ROS2Node, TopicBus

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "backend" / "neuropain_history.db"


class HistoryDBNode(ROS2Node):
    """Minimal, zero-Face-ID SQLite scan history service node."""

    def __init__(self, bus: TopicBus, db_path: Optional[Path] = None) -> None:
        super().__init__("history_db_node", bus)
        self._db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self._db_lock = threading.Lock()
        self._history_calls = 0
        self._ensure_tables()
        self.create_service("/history/query", self._srv_history_query)

    def bind_db_path(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        with self._db_lock:
            conn = sqlite3.connect(str(self._db_path))
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS scan_history (
                        id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        patient_name TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS scan_sessions (
                        id TEXT PRIMARY KEY,
                        patient_name TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        pspi_score REAL,
                        bpm REAL,
                        alertness_pct REAL,
                        age_estimate TEXT,
                        payload_json TEXT
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _srv_history_query(self, req: Dict[str, Any]) -> Dict[str, Any]:
        self._history_calls += 1
        action = str(req.get("action") or "list").strip().lower()
        limit = max(1, min(100, int(req.get("limit", 50))))

        with self._db_lock:
            conn = sqlite3.connect(str(self._db_path))
            try:
                if action == "clear":
                    conn.execute("DELETE FROM scan_history")
                    conn.execute("DELETE FROM scan_sessions")
                    conn.commit()
                    return {"ok": True, "cleared": True}

                if action == "delete":
                    rec_id = str(req.get("id") or req.get("sessionId") or "")
                    if rec_id:
                        conn.execute("DELETE FROM scan_history WHERE id = ?", (rec_id,))
                        conn.execute("DELETE FROM scan_sessions WHERE id = ?", (rec_id,))
                        conn.commit()
                    return {"ok": True, "deletedId": rec_id}

                if action == "save":
                    rec_id = str(req.get("sessionId") or req.get("id") or f"scan-{uuid.uuid4().hex[:12]}")
                    ts = str(req.get("timestamp") or datetime.now(timezone.utc).isoformat())
                    patient_name = str(req.get("patientName") or "Anonymous Patient").strip() or "Anonymous Patient"
                    full_result = req.get("fullResult")
                    payload_str = json.dumps(full_result if full_result is not None else req)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO scan_sessions
                        (id, patient_name, timestamp, pspi_score, bpm, alertness_pct, age_estimate, payload_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec_id,
                            patient_name,
                            ts,
                            req.get("pspiScore"),
                            req.get("bpm"),
                            req.get("alertnessPct"),
                            req.get("ageEstimate"),
                            payload_str,
                        ),
                    )
                    if isinstance(full_result, dict):
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO scan_history (id, timestamp, patient_name, payload_json)
                            VALUES (?, ?, ?, ?)
                            """,
                            (rec_id, ts, patient_name, json.dumps(full_result)),
                        )
                    conn.commit()
                    return {"ok": True, "sessionId": rec_id, "patientName": patient_name}

                # Default: list records
                rows = conn.execute(
                    "SELECT payload_json FROM scan_history ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                records: List[Dict[str, Any]] = []
                for (raw_json,) in rows:
                    try:
                        records.append(json.loads(raw_json))
                    except Exception:
                        continue

                sess_rows = conn.execute(
                    """
                    SELECT id, patient_name, timestamp, pspi_score, bpm, alertness_pct, age_estimate
                    FROM scan_sessions ORDER BY timestamp DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                sessions = [
                    {
                        "id": r[0],
                        "patientName": r[1],
                        "timestamp": r[2],
                        "pspiScore": r[3],
                        "bpm": r[4],
                        "alertnessPct": r[5],
                        "ageEstimate": r[6],
                    }
                    for r in sess_rows
                ]
                return {"ok": True, "records": records, "sessions": sessions}
            finally:
                conn.close()

    def health(self) -> Dict[str, Any]:
        h = super().health()
        h["historyCalls"] = self._history_calls
        return h
