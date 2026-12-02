"""SQLite persistence layer for campaign metrics, agent runs, and human approval queue."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

HUB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = HUB_ROOT / "data" / "marketing_platform.db"
DEFAULT_SAMPLE_CSV = HUB_ROOT / "data" / "sample_campaigns.csv"

REQUIRED_CAMPAIGN_COLUMNS = [
    "date",
    "campaign_name",
    "channel",
    "impressions",
    "clicks",
    "ad_spend",
    "conversions",
    "revenue",
]


class DatabaseManager:
    """SQLite helper for campaigns, agent execution logs, and human-approval actions."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS campaigns_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    campaign_name TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    objective TEXT DEFAULT 'Conversions',
                    impressions INTEGER DEFAULT 0,
                    clicks INTEGER DEFAULT 0,
                    ad_spend REAL DEFAULT 0.0,
                    conversions INTEGER DEFAULT 0,
                    revenue REAL DEFAULT 0.0,
                    data_source TEXT NOT NULL DEFAULT 'sample_simulated',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    request_text TEXT NOT NULL,
                    orchestrator_plan_json TEXT NOT NULL,
                    agent_results_json TEXT NOT NULL,
                    synthesis_json TEXT,
                    data_provenance TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS approval_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source_agent TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    target_entity TEXT NOT NULL,
                    description TEXT NOT NULL,
                    estimated_budget_impact TEXT NOT NULL,
                    risk_level TEXT NOT NULL DEFAULT 'medium',
                    status TEXT NOT NULL DEFAULT 'pending_approval',
                    reviewer_note TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def seed_if_empty(self) -> int:
        """Seed SQLite with data/sample_campaigns.csv if no campaign rows exist."""
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM campaigns_metrics").fetchone()[0]
            if count > 0:
                return 0
        if not DEFAULT_SAMPLE_CSV.exists():
            return 0
        df = pd.read_csv(DEFAULT_SAMPLE_CSV)
        df["data_source"] = "sample_simulated"
        return self._insert_campaigns_df(df, replace_existing=False)

    def reset_to_sample_data(self) -> int:
        """Replace stored campaign rows with data/sample_campaigns.csv."""
        df = pd.read_csv(DEFAULT_SAMPLE_CSV)
        df["data_source"] = "sample_simulated"
        return self._insert_campaigns_df(df, replace_existing=True)

    def import_actual_csv(self, df: pd.DataFrame, replace_existing: bool = True) -> int:
        """Validate and import user-uploaded actual campaign metrics."""
        normalized = df.copy()
        normalized.columns = [str(c).strip().lower().replace(" ", "_") for c in normalized.columns]
        missing = [col for col in REQUIRED_CAMPAIGN_COLUMNS if col not in normalized.columns]
        if missing:
            raise ValueError(f"Uploaded CSV is missing required columns: {', '.join(missing)}")
        if "objective" not in normalized.columns:
            normalized["objective"] = "Conversions"
        normalized["data_source"] = "uploaded_actual"
        return self._insert_campaigns_df(normalized, replace_existing=replace_existing)

    def _insert_campaigns_df(self, df: pd.DataFrame, replace_existing: bool) -> int:
        now = self._utc_now()
        rows = []
        for _, row in df.iterrows():
            rows.append(
                (
                    str(row.get("date", "")),
                    str(row.get("campaign_name", "Unnamed Campaign")),
                    str(row.get("channel", "Unknown")),
                    str(row.get("objective", "Conversions")),
                    int(pd.to_numeric(row.get("impressions", 0), errors="coerce") or 0),
                    int(pd.to_numeric(row.get("clicks", 0), errors="coerce") or 0),
                    float(pd.to_numeric(row.get("ad_spend", 0.0), errors="coerce") or 0.0),
                    int(pd.to_numeric(row.get("conversions", 0), errors="coerce") or 0),
                    float(pd.to_numeric(row.get("revenue", 0.0), errors="coerce") or 0.0),
                    str(row.get("data_source", "sample_simulated")),
                    now,
                )
            )
        with self._connect() as conn:
            if replace_existing:
                conn.execute("DELETE FROM campaigns_metrics")
            conn.executemany(
                """
                INSERT INTO campaigns_metrics (
                    date, campaign_name, channel, objective,
                    impressions, clicks, ad_spend, conversions, revenue,
                    data_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def get_campaigns_df(self, channel: Optional[str] = None) -> pd.DataFrame:
        """Fetch campaign metrics as a DataFrame."""
        query = (
            "SELECT date, campaign_name, channel, objective, impressions, clicks, "
            "ad_spend, conversions, revenue, data_source FROM campaigns_metrics"
        )
        params: tuple[Any, ...] = ()
        if channel and channel != "All":
            query += " WHERE channel = ?"
            params = (channel,)
        query += " ORDER BY date ASC, campaign_name ASC"
        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def log_agent_run(
        self,
        request_text: str,
        orchestrator_plan: Dict[str, Any],
        agent_results: Dict[str, Any],
        synthesis: Optional[Dict[str, Any]],
        data_provenance: str,
    ) -> int:
        """Persist an orchestrator execution record."""
        now = self._utc_now()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO agent_runs (
                    created_at, request_text, orchestrator_plan_json,
                    agent_results_json, synthesis_json, data_provenance
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    request_text,
                    json.dumps(orchestrator_plan, default=str),
                    json.dumps(agent_results, default=str),
                    json.dumps(synthesis, default=str) if synthesis is not None else None,
                    data_provenance,
                ),
            )
            return int(cursor.lastrowid)

    def get_recent_agent_runs(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve recent orchestrator runs."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, request_text, orchestrator_plan_json, "
                "agent_results_json, synthesis_json, data_provenance "
                "FROM agent_runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "request_text": row["request_text"],
                "orchestrator_plan": json.loads(row["orchestrator_plan_json"]),
                "agent_results": json.loads(row["agent_results_json"]),
                "synthesis": json.loads(row["synthesis_json"]) if row["synthesis_json"] else None,
                "data_provenance": row["data_provenance"],
            }
            for row in rows
        ]

    def enqueue_approval_actions(self, actions: List[Dict[str, Any]]) -> List[int]:
        """Store proposed external marketing actions as pending_approval."""
        if not actions:
            return []
        now = self._utc_now()
        inserted_ids: List[int] = []
        with self._connect() as conn:
            for action in actions:
                cursor = conn.execute(
                    """
                    INSERT INTO approval_queue (
                        created_at, source_agent, action_type, channel,
                        target_entity, description, estimated_budget_impact,
                        risk_level, status, reviewer_note, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending_approval', '', ?)
                    """,
                    (
                        now,
                        str(action.get("source_agent", "orchestrator")),
                        str(action.get("action_type", "campaign_change")),
                        str(action.get("channel", "Paid Media")),
                        str(action.get("target_entity", "Campaign")),
                        str(action.get("description", "")),
                        str(action.get("estimated_budget_impact", "Unspecified")),
                        str(action.get("risk_level", "medium")),
                        now,
                    ),
                )
                inserted_ids.append(int(cursor.lastrowid))
        return inserted_ids

    def list_approvals(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return queued actions filtered optionally by status."""
        query = "SELECT * FROM approval_queue"
        params: tuple[Any, ...] = ()
        if status and status != "all":
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def update_approval_status(self, approval_id: int, status: str, reviewer_note: str = "") -> None:
        """Update human review status (never triggers automatic ad spend)."""
        allowed = {"pending_approval", "approved_for_manual_execution", "rejected"}
        if status not in allowed:
            raise ValueError(f"Invalid approval status '{status}'. Must be one of {sorted(allowed)}.")
        now = self._utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE approval_queue SET status = ?, reviewer_note = ?, updated_at = ? WHERE id = ?",
                (status, reviewer_note, now, approval_id),
            )
