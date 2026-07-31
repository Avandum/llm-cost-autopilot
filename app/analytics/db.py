"""
SQLite Database Layer for LLM Cost Autopilot.

Manages persistent audit logging for requests, quality scores, escalations,
user feedback loops, and provider health metrics.
"""

import sqlite3
import logging
import hashlib
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from contextlib import contextmanager

from app.config.settings import settings

logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Manages SQLite database connections, schema migrations, and queries.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or settings.db_path
        self._init_db()

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """
        Create tables if they do not exist.
        """
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS requests_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT UNIQUE,
                    prompt_hash TEXT,
                    prompt TEXT,
                    task_category TEXT,
                    complexity_level TEXT,
                    chosen_model TEXT,
                    latency_ms REAL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    quality_score REAL,
                    was_escalated INTEGER,
                    escalation_reason TEXT,
                    estimated_cost_usd REAL,
                    baseline_cost_usd REAL,
                    cost_saved_usd REAL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS feedback_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT,
                    user_feedback_score REAL,
                    corrected_model TEXT,
                    comments TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS provider_health_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT,
                    model_name TEXT,
                    status TEXT,
                    error_count INTEGER,
                    average_latency_ms REAL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                );
            """)
            conn.commit()
            logger.info(f"SQLite database initialized at {self.db_path}.")

    @staticmethod
    def hash_prompt(prompt: str) -> str:
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]

    def log_request(
        self,
        request_id: str,
        prompt: str,
        task_category: str,
        complexity_level: str,
        chosen_model: str,
        latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        quality_score: float,
        was_escalated: bool,
        escalation_reason: Optional[str],
        estimated_cost_usd: float,
        baseline_cost_usd: float,
        cost_saved_usd: float,
    ) -> None:
        """
        Insert completed request log into SQLite database.
        """
        prompt_hash = self.hash_prompt(prompt)
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO requests_log (
                    request_id, prompt_hash, prompt, task_category, complexity_level,
                    chosen_model, latency_ms, input_tokens, output_tokens,
                    quality_score, was_escalated, escalation_reason,
                    estimated_cost_usd, baseline_cost_usd, cost_saved_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                request_id, prompt_hash, prompt, task_category, complexity_level,
                chosen_model, latency_ms, input_tokens, output_tokens,
                quality_score, int(was_escalated), escalation_reason or "",
                estimated_cost_usd, baseline_cost_usd, cost_saved_usd
            ))
            conn.commit()

    def log_feedback(
        self,
        request_id: str,
        user_feedback_score: float,
        corrected_model: Optional[str] = None,
        comments: Optional[str] = None,
    ) -> None:
        """
        Log user feedback for a request to support classifier retraining.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO feedback_log (request_id, user_feedback_score, corrected_model, comments)
                VALUES (?, ?, ?, ?)
            """, (request_id, user_feedback_score, corrected_model or "", comments or ""))
            conn.commit()

    def log_provider_health(
        self,
        provider: str,
        model_name: str,
        status: str,
        error_count: int,
        average_latency_ms: float,
    ) -> None:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO provider_health_log (provider, model_name, status, error_count, average_latency_ms)
                VALUES (?, ?, ?, ?, ?)
            """, (provider, model_name, status, error_count, average_latency_ms))
            conn.commit()


# Singleton DB instance
db_manager = DatabaseManager()
