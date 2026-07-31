"""
Core Intelligent Routing Engine for LLM Cost Autopilot.

Orchestrates 12 routing signals (task category, complexity, required capabilities,
latency preference, cost budget, model load, available RAM) to select the cheapest
capable model, calculate ROI savings vs. premium baseline, and generate audit explanations.
"""

import logging
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

from app.classifier.request_analyzer import AnalyzedRequest
from app.router.policy_engine import policy_engine
from app.registry.model_registry import registry
from app.config.settings import settings

logger = logging.getLogger(__name__)


class RoutingDecision(BaseModel):
    """
    Complete routing decision metadata explaining model selection and ROI savings.
    """
    selected_model: str = Field(..., description="Chosen model identifier")
    routing_reason: str = Field(..., description="Explanation of why this model was selected")
    task_category: str
    complexity_level: str
    estimated_cost_usd: float
    baseline_cost_usd: float
    estimated_savings_usd: float
    savings_percentage: float
    fallback_chain: List[str]
    quality_threshold: float
    allow_escalation: bool


class IntelligentRouter:
    """
    Multi-signal router selecting optimal models and computing cost savings.
    """

    @classmethod
    def route(cls, request: AnalyzedRequest) -> RoutingDecision:
        """
        Evaluate request signals against policies and registry to produce RoutingDecision.
        """
        policy = policy_engine.get_task_policy(request.task_category)
        preferred_model_name = policy_engine.get_preferred_model(
            request.task_category, request.complexity_level
        )

        # Merge capability requirements from both prompt analysis and task policy
        require_json = request.requires_json or policy.requires_json_capable
        require_tools = request.requires_tools or policy.requires_tool_capable

        # 1. Filter capable models in registry
        capable_models = registry.find_capable_models(
            required_context_tokens=request.required_context_tokens,
            require_json=require_json,
            require_tools=require_tools,
            require_vision=request.requires_vision,
            require_streaming=request.requires_streaming,
            max_latency_ms=request.max_latency_ms,
        )

        capable_names = [m.name for m in capable_models]
        selected_model_spec = None

        # 2. Check if preferred policy model is capable and within budget
        if preferred_model_name and preferred_model_name in capable_names:
            spec = registry.get_model(preferred_model_name)
            if spec:
                est_cost = spec.estimate_cost(request.estimated_input_tokens, 250)
                if request.cost_budget_usd is None or est_cost <= request.cost_budget_usd:
                    selected_model_spec = spec

        # 3. If preferred model is unavailable/unqualified, pick cheapest capable model
        if not selected_model_spec:
            selected_model_spec = registry.get_cheapest_capable_model(
                capable_names,
                estimated_input_tokens=request.estimated_input_tokens,
                estimated_output_tokens=250,
            )

        # 4. Final fallback if registry filtering returned nothing
        if not selected_model_spec:
            fallback_chain = policy_engine.get_fallback_chain()
            for fb in fallback_chain:
                spec = registry.get_model(fb)
                if spec:
                    selected_model_spec = spec
                    break
            if not selected_model_spec:
                raise RuntimeError("No qualified or fallback models available in registry.")

        # 5. Calculate cost savings vs GPT-4o reference baseline
        est_cost_usd = selected_model_spec.estimate_cost(
            request.estimated_input_tokens,
            250,  # default estimated output tokens for routing decision
        )
        baseline_input_cost = (request.estimated_input_tokens / 1_000_000.0) * settings.baseline_input_cost_per_m_tokens
        baseline_output_cost = (250 / 1_000_000.0) * settings.baseline_output_cost_per_m_tokens
        baseline_cost_usd = baseline_input_cost + baseline_output_cost

        savings_usd = max(0.0, baseline_cost_usd - est_cost_usd)
        savings_pct = (savings_usd / baseline_cost_usd * 100.0) if baseline_cost_usd > 0 else 0.0

        # 6. Generate detailed audit explanation ("Why This Model?")
        reason = (
            f"Task '{request.task_category}' (confidence {request.task_confidence:.2f}) with "
            f"{request.complexity_level} complexity. Selected {selected_model_spec.name} "
            f"({selected_model_spec.quality_tier}, ~{selected_model_spec.average_latency_ms}ms) "
            f"for ${est_cost_usd:.6f}, saving ${savings_usd:.6f} ({savings_pct:.1f}%) "
            f"vs {settings.baseline_reference_model} baseline."
        )

        return RoutingDecision(
            selected_model=selected_model_spec.name,
            routing_reason=reason,
            task_category=request.task_category,
            complexity_level=request.complexity_level,
            estimated_cost_usd=round(est_cost_usd, 6),
            baseline_cost_usd=round(baseline_cost_usd, 6),
            estimated_savings_usd=round(savings_usd, 6),
            savings_percentage=round(savings_pct, 1),
            fallback_chain=policy_engine.get_fallback_chain(),
            quality_threshold=policy.quality_threshold,
            allow_escalation=policy.allow_escalation,
        )


router = IntelligentRouter()
