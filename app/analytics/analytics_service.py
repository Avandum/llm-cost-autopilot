"""
Analytics Service for LLM Cost Autopilot.

Queries SQLite database to aggregate enterprise KPIs, cost savings time series,
model distribution, quality trends, and request replay for debugging.
"""

import logging
from typing import Dict, Any, List, Optional

from app.analytics.db import db_manager
from app.classifier.request_analyzer import request_analyzer
from app.router.router import router

logger = logging.getLogger(__name__)


class AnalyticsService:
    """
    Provides aggregated analytics and KPI metrics for dashboard and REST endpoints.
    """

    @classmethod
    def get_summary_stats(cls) -> Dict[str, Any]:
        """
        Aggregate total requests, total savings, avg quality, avg latency, and escalation rate.
        """
        with db_manager.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT
                    COUNT(*) as total_requests,
                    SUM(cost_saved_usd) as total_saved_usd,
                    SUM(estimated_cost_usd) as total_cost_usd,
                    SUM(baseline_cost_usd) as total_baseline_usd,
                    AVG(latency_ms) as avg_latency_ms,
                    AVG(quality_score) as avg_quality_score,
                    SUM(was_escalated) as total_escalated
                FROM requests_log;
            """)
            row = cursor.fetchone()

        if not row or row["total_requests"] == 0:
            return {
                "total_requests": 0,
                "total_saved_usd": 0.00,
                "total_cost_usd": 0.00,
                "total_baseline_usd": 0.00,
                "savings_percentage": 0.0,
                "avg_latency_ms": 0.0,
                "avg_quality_score": 0.0,
                "escalation_rate_pct": 0.0,
            }

        total_reqs = row["total_requests"]
        total_saved = row["total_saved_usd"] or 0.0
        total_baseline = row["total_baseline_usd"] or 0.0
        savings_pct = (total_saved / total_baseline * 100.0) if total_baseline > 0 else 0.0
        total_esc = row["total_escalated"] or 0

        return {
            "total_requests": total_reqs,
            "total_saved_usd": round(total_saved, 4),
            "total_cost_usd": round(row["total_cost_usd"] or 0.0, 4),
            "total_baseline_usd": round(total_baseline, 4),
            "savings_percentage": round(savings_pct, 1),
            "avg_latency_ms": round(row["avg_latency_ms"] or 0.0, 1),
            "avg_quality_score": round(row["avg_quality_score"] or 0.0, 2),
            "escalation_rate_pct": round((total_esc / total_reqs) * 100.0, 1),
        }

    @classmethod
    def get_model_usage_distribution(cls) -> Dict[str, int]:
        """
        Get count of requests per selected model.
        """
        dist = {}
        with db_manager.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT chosen_model, COUNT(*) as cnt
                FROM requests_log
                GROUP BY chosen_model;
            """)
            for row in cursor.fetchall():
                dist[row["chosen_model"]] = row["cnt"]
        return dist

    @classmethod
    def get_task_type_distribution(cls) -> Dict[str, int]:
        """
        Get count of requests per task category.
        """
        dist = {}
        with db_manager.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT task_category, COUNT(*) as cnt
                FROM requests_log
                GROUP BY task_category;
            """)
            for row in cursor.fetchall():
                dist[row["task_category"]] = row["cnt"]
        return dist

    @classmethod
    def get_recent_requests(cls, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Retrieve recent request logs.
        """
        with db_manager.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM requests_log
                ORDER BY id DESC
                LIMIT ?;
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    @classmethod
    def replay_request(cls, request_id_or_hash: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve past request and re-run through current routing rules for debugging.
        """
        with db_manager.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM requests_log
                WHERE request_id = ? OR prompt_hash = ?
                LIMIT 1;
            """, (request_id_or_hash, request_id_or_hash))
            row = cursor.fetchone()

        if not row:
            return None

        prompt = row["prompt"]
        analyzed = request_analyzer.analyze(prompt=prompt)
        new_decision = router.route(analyzed)

        return {
            "original_request": dict(row),
            "replayed_analysis": analyzed.model_dump(),
            "replayed_decision": new_decision.model_dump(),
        }


analytics_service = AnalyticsService()
