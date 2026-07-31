"""
REST API Endpoints for LLM Cost Autopilot.

Exposes endpoints for completions, model registry inspection, stats KPIs,
provider health monitoring, policy updates, analytics graphs, benchmarking,
request replay, and user feedback loops.
"""

import uuid
import time
import logging
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, status

from app.api.schemas import (
    CompletionRequest,
    CompletionResponsePayload,
    FeedbackRequest,
    ReplayRequest,
    PolicyUpdateRequest,
)
from app.classifier.request_analyzer import request_analyzer
from app.router.ab_router import ab_router
from app.providers.provider_manager import provider_manager
from app.evaluation.evaluator import quality_evaluator
from app.evaluation.escalation import escalation_manager
from app.analytics.db import db_manager
from app.analytics.metrics import record_request_metrics
from app.analytics.analytics_service import analytics_service
from app.registry.model_registry import registry
from app.router.policy_engine import policy_engine
from app.config.settings import settings

logger = logging.getLogger(__name__)
api_router = APIRouter()


@api_router.post(
    "/completions",
    response_model=CompletionResponsePayload,
    status_code=status.HTTP_200_OK,
    summary="Intelligent LLM Completion with Automatic Cost Optimization",
)
async def create_completion(request: CompletionRequest) -> CompletionResponsePayload:
    """
    Analyze prompt, select optimal model via policy engine, execute inference with fallback,
    verify quality, escalate if needed, log ROI metrics, and return completion metadata.
    """
    request_id = str(uuid.uuid4())[:8]

    # 1. Analyze prompt signals
    analyzed = request_analyzer.analyze(
        prompt=request.prompt,
        system_prompt=request.system_prompt,
        require_json=request.json_mode,
        max_latency_ms=request.max_latency_ms,
        cost_budget_usd=request.cost_budget_usd,
    )

    # 2. Route request to optimal model (with optional A/B canary split)
    decision = ab_router.route(
        request=analyzed,
        canary_traffic_percentage=request.canary_traffic_percentage,
        canary_model_name=request.canary_model_name,
    )

    # 3. Execute inference using ProviderManager with fallback
    try:
        completion_res = await provider_manager.execute_completion(
            model_name=decision.selected_model,
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            json_mode=request.json_mode,
            fallback_chain=decision.fallback_chain,
        )
    except Exception as e:
        logger.error(f"Completion failed on all models for req {request_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"LLM inference unavailable across fallback chain: {e}",
        )

    # 4. Verify quality score
    eval_result = quality_evaluator.evaluate(
        output_text=completion_res.text,
        task_category=analyzed.task_category,
        requires_json=analyzed.requires_json,
    )
    quality_score = eval_result["quality_score"]

    # 5. Check if quality is below threshold and escalate if permitted
    final_res, was_escalated, esc_reason = await escalation_manager.evaluate_and_escalate(
        prompt=request.prompt,
        initial_response=completion_res,
        quality_score=quality_score,
        quality_threshold=decision.quality_threshold,
        allow_escalation=request.allow_escalation and decision.allow_escalation,
        system_prompt=request.system_prompt,
        json_mode=request.json_mode,
    )

    # Recalculate cost if escalated
    final_model_spec = registry.get_model(final_res.model)
    if final_model_spec:
        est_cost_usd = final_model_spec.estimate_cost(final_res.input_tokens, final_res.output_tokens)
    else:
        est_cost_usd = decision.estimated_cost_usd

    cost_saved_usd = max(0.0, decision.baseline_cost_usd - est_cost_usd)
    savings_pct = (
        (cost_saved_usd / decision.baseline_cost_usd * 100.0)
        if decision.baseline_cost_usd > 0
        else 0.0
    )

    # 6. Log request to SQLite database and export Prometheus metrics
    db_manager.log_request(
        request_id=request_id,
        prompt=request.prompt,
        task_category=analyzed.task_category,
        complexity_level=analyzed.complexity_level,
        chosen_model=final_res.model,
        latency_ms=final_res.latency_ms,
        input_tokens=final_res.input_tokens,
        output_tokens=final_res.output_tokens,
        quality_score=quality_score,
        was_escalated=was_escalated,
        escalation_reason=esc_reason,
        estimated_cost_usd=round(est_cost_usd, 6),
        baseline_cost_usd=round(decision.baseline_cost_usd, 6),
        cost_saved_usd=round(cost_saved_usd, 6),
    )

    record_request_metrics(
        task_category=analyzed.task_category,
        chosen_model=final_res.model,
        complexity_level=analyzed.complexity_level,
        latency_ms=final_res.latency_ms,
        cost_saved_usd=cost_saved_usd,
        was_escalated=was_escalated,
        escalation_reason=esc_reason or "",
    )

    return CompletionResponsePayload(
        request_id=request_id,
        response_text=final_res.text,
        selected_model=final_res.model,
        routing_reason=decision.routing_reason,
        task_category=analyzed.task_category,
        complexity_level=analyzed.complexity_level,
        latency_ms=round(final_res.latency_ms, 2),
        input_tokens=final_res.input_tokens,
        output_tokens=final_res.output_tokens,
        quality_score=quality_score,
        was_escalated=was_escalated,
        escalation_reason=esc_reason,
        estimated_cost_usd=round(est_cost_usd, 6),
        baseline_cost_usd=round(decision.baseline_cost_usd, 6),
        estimated_savings_usd=round(cost_saved_usd, 6),
        savings_percentage=round(savings_pct, 1),
        is_simulated=final_res.is_simulated,
    )


@api_router.get("/models", summary="List Registered Models and Capabilities")
async def get_models() -> List[Dict[str, Any]]:
    """
    Return all models in the Model Registry along with pricing and capabilities.
    """
    return [m.model_dump() for m in registry.list_models()]


@api_router.get("/stats", summary="Get Aggregated KPI Statistics")
async def get_stats() -> Dict[str, Any]:
    """
    Return summary KPI metrics: total requests, cost savings, average latency, and escalation rate.
    """
    return analytics_service.get_summary_stats()


@api_router.get("/providers", summary="Get Provider Health Status Reports")
async def get_providers() -> List[Dict[str, Any]]:
    """
    Return health status and circuit breaker state for all registered model providers.
    """
    reports = await provider_manager.get_provider_health_reports()
    return [r.model_dump() for r in reports]


@api_router.get("/router", summary="Get Current Routing Policies")
async def get_router_policy() -> Dict[str, Any]:
    """
    Return current routing policies across all 14 task categories and default settings.
    """
    policies = {}
    for task_name, rule in policy_engine.task_policies.items():
        policies[task_name] = rule.model_dump()
    return {
        "default_fallback_chain": policy_engine.default_fallback_chain,
        "default_quality_threshold": policy_engine.default_quality_threshold,
        "task_policies": policies,
    }


@api_router.put("/router", summary="Update Task Routing Policy")
async def update_router_policy(update: PolicyUpdateRequest) -> Dict[str, str]:
    """
    Dynamically update routing policy parameters for a specific task category.
    """
    rule = policy_engine.task_policies.get(update.task_category)
    if not rule:
        raise HTTPException(status_code=404, detail=f"Task category '{update.task_category}' not found.")

    if update.preferred_models is not None:
        rule.preferred_models.update(update.preferred_models)
    if update.max_cost_per_m_input is not None:
        rule.max_cost_per_m_input = update.max_cost_per_m_input
    if update.quality_threshold is not None:
        rule.quality_threshold = update.quality_threshold
    if update.allow_escalation is not None:
        rule.allow_escalation = update.allow_escalation

    logger.info(f"Updated policy for task '{update.task_category}': {rule}")
    return {"status": "success", "message": f"Updated policy for {update.task_category}"}


@api_router.get("/analytics", summary="Get Detailed Analytics Charts Data")
async def get_analytics_data() -> Dict[str, Any]:
    """
    Return model distribution, task type distribution, and recent request logs for dashboard charts.
    """
    return {
        "summary": analytics_service.get_summary_stats(),
        "model_distribution": analytics_service.get_model_usage_distribution(),
        "task_distribution": analytics_service.get_task_type_distribution(),
        "recent_requests": analytics_service.get_recent_requests(limit=50),
    }


@api_router.get("/benchmarks", summary="Get Latest Automated Benchmark Results")
async def get_benchmarks() -> Dict[str, Any]:
    """
    Retrieve latest automated benchmark results across models and task types.
    """
    from pathlib import Path
    import json
    report_file = Path(settings.models_registry_file).parent.parent.parent / "reports" / "latest_benchmark.json"
    if not report_file.exists():
        return {"status": "no_benchmark", "message": "No benchmark report found. Run benchmark runner."}
    try:
        with open(report_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return {"status": "error", "message": str(e)}


@api_router.post("/replay", summary="Replay Past Request for Debugging")
async def replay_request(request: ReplayRequest) -> Dict[str, Any]:
    """
    Replay a historical request through current routing policies to debug decisions.
    """
    result = analytics_service.replay_request(request.request_id_or_hash)
    if not result:
        raise HTTPException(status_code=404, detail="Request log not found in database.")
    return result


@api_router.post("/feedback", summary="Log User Feedback for Classifier Retraining")
async def submit_feedback(request: FeedbackRequest) -> Dict[str, str]:
    """
    Submit user feedback for a request to continuously improve task classification and routing.
    """
    db_manager.log_feedback(
        request_id=request.request_id,
        user_feedback_score=request.user_feedback_score,
        corrected_model=request.corrected_model,
        comments=request.comments,
    )
    return {"status": "success", "message": f"Feedback logged for request {request.request_id}"}
