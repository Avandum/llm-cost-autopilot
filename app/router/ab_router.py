"""
A/B Routing and Canary Rollout Orchestration.

Supports traffic splitting and experimental routing for testing new models,
prompts, or policy variations in production.
"""

import random
import logging
from typing import Optional

from app.classifier.request_analyzer import AnalyzedRequest
from app.router.router import IntelligentRouter, RoutingDecision
from app.registry.model_registry import registry

logger = logging.getLogger(__name__)


class ABRouter:
    """
    Extends IntelligentRouter with Canary rollout and A/B testing support.
    """

    @classmethod
    def route(
        cls,
        request: AnalyzedRequest,
        canary_traffic_percentage: float = 0.0,
        canary_model_name: Optional[str] = None,
    ) -> RoutingDecision:
        """
        Execute normal routing with optional percentage-based canary failforward.
        """
        decision = IntelligentRouter.route(request)

        # Check if canary rollout is requested and model exists in registry
        if (
            canary_model_name
            and canary_traffic_percentage > 0.0
            and (random.random() * 100.0) < canary_traffic_percentage
        ):
            canary_spec = registry.get_model(canary_model_name)
            if canary_spec and canary_spec.name != decision.selected_model:
                logger.info(
                    f"A/B Canary routing triggered: rerouting from {decision.selected_model} to {canary_model_name}."
                )
                decision.selected_model = canary_spec.name
                decision.routing_reason = (
                    f"[CANARY EXPERIMENT] Rerouted to {canary_model_name} "
                    f"(Traffic split: {canary_traffic_percentage}%). " + decision.routing_reason
                )

        return decision


ab_router = ABRouter()
