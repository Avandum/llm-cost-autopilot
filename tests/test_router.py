"""
Unit tests for IntelligentRouter, PolicyEngine, and A/B Canary routing.
"""

from app.classifier.request_analyzer import request_analyzer
from app.router.router import router
from app.router.ab_router import ab_router


def test_router_simple_task():
    analyzed = request_analyzer.analyze("Correct this grammar: He don't know.")
    decision = router.route(analyzed)

    assert "gemma" in decision.selected_model.lower() or "llama" in decision.selected_model.lower()
    assert decision.estimated_cost_usd < decision.baseline_cost_usd
    assert decision.estimated_savings_usd > 0
    assert "Why This Model?" in decision.routing_reason or "Selected" in decision.routing_reason


def test_router_expert_task():
    analyzed = request_analyzer.analyze(
        "Analyze this legal contract and identify contradictory clauses regarding liability indemnification."
    )
    decision = router.route(analyzed)

    assert decision.selected_model == "qwen2.5:7b-instruct"
    assert decision.complexity_level in ("Hard", "Expert")
    assert len(decision.fallback_chain) > 0


def test_ab_canary_routing():
    analyzed = request_analyzer.analyze("Correct this grammar: test sentence.")
    # Force 100% canary traffic to Llama 3.2
    decision = ab_router.route(
        request=analyzed,
        canary_traffic_percentage=100.0,
        canary_model_name="llama3.2",
    )
    assert decision.selected_model == "llama3.2"
    assert "[CANARY EXPERIMENT]" in decision.routing_reason
