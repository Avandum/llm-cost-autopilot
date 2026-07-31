"""
Integration tests for FastAPI Gateway REST API endpoints.
"""

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["app"] == "LLM Cost Autopilot"


def test_list_models_endpoint():
    res = client.get("/v1/models")
    assert res.status_code == 200
    models = res.json()
    assert len(models) >= 4


def test_stats_endpoint():
    res = client.get("/v1/stats")
    assert res.status_code == 200
    data = res.json()
    assert "total_requests" in data
    assert "total_saved_usd" in data


def test_providers_endpoint():
    res = client.get("/v1/providers")
    assert res.status_code == 200
    providers = res.json()
    assert isinstance(providers, list)
    assert len(providers) >= 4


def test_router_policy_endpoints():
    res_get = client.get("/v1/router")
    assert res_get.status_code == 200
    policy_data = res_get.json()
    assert "task_policies" in policy_data

    res_put = client.put(
        "/v1/router",
        json={
            "task_category": "grammar",
            "quality_threshold": 0.72,
        },
    )
    assert res_put.status_code == 200
    assert "Updated policy" in res_put.json()["message"]


def test_completions_endpoint():
    res = client.post(
        "/v1/completions",
        json={
            "prompt": "Correct this grammar: He don't know.",
            "max_tokens": 100,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert "request_id" in data
    assert "response_text" in data
    assert "selected_model" in data
    assert "routing_reason" in data
    assert "estimated_savings_usd" in data
    assert data["savings_percentage"] > 0


def test_feedback_endpoint():
    res = client.post(
        "/v1/feedback",
        json={
            "request_id": "test_req_123",
            "user_feedback_score": 1.0,
            "comments": "Great routing decision!",
        },
    )
    assert res.status_code == 200
    assert "Feedback logged" in res.json()["message"]
