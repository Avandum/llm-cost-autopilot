"""
Unit tests for QualityEvaluator and EscalationManager.
"""

import pytest
from app.evaluation.evaluator import quality_evaluator
from app.evaluation.escalation import escalation_manager
from app.providers.base import CompletionResponse


def test_quality_evaluator_json_schema():
    valid_json = '{"name": "test", "value": 123}'
    passed, score = quality_evaluator.validate_json_schema(valid_json)
    assert passed is True
    assert score == 1.0

    invalid_json = "not valid json {"
    passed_inv, score_inv = quality_evaluator.validate_json_schema(invalid_json)
    assert passed_inv is False


def test_quality_evaluator_rouge_l():
    cand = "Microservices break monoliths into modular services."
    ref = "Microservices decouple monolithic applications into independent services."
    rouge = quality_evaluator.compute_rouge_l(cand, ref)
    assert 0.0 < rouge <= 1.0


def test_quality_evaluator_semantic_similarity():
    sim = quality_evaluator.compute_semantic_similarity(
        "She does not like going to work.",
        "She doesn't like going to work.",
    )
    assert sim >= 0.70


@pytest.mark.asyncio
async def test_escalation_manager():
    initial_res = CompletionResponse(
        text="bad short output",
        model="gemma3:4b",
        latency_ms=100.0,
        input_tokens=10,
        output_tokens=5,
    )

    final_res, was_escalated, reason = await escalation_manager.evaluate_and_escalate(
        prompt="Analyze this legal contract clause.",
        initial_response=initial_res,
        quality_score=0.45,
        quality_threshold=0.75,
        allow_escalation=True,
    )

    assert was_escalated is True
    assert final_res.model == "qwen2.5:7b-instruct"
    assert "fell below task threshold" in reason
