"""
Automatic Escalation Manager for LLM Cost Autopilot.

Monitors quality verification scores and automatically re-routes requests
to stronger reference models when initial model output falls below quality thresholds.
"""

import logging
from typing import Optional, Dict, Any, Tuple

from app.providers.base import CompletionResponse
from app.providers.provider_manager import provider_manager
from app.config.settings import settings
from app.registry.model_registry import registry

logger = logging.getLogger(__name__)


class EscalationManager:
    """
    Manages automatic escalation to Tier 3 / reference models when quality is low.
    """

    @classmethod
    async def evaluate_and_escalate(
        cls,
        prompt: str,
        initial_response: CompletionResponse,
        quality_score: float,
        quality_threshold: float,
        allow_escalation: bool = True,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
    ) -> Tuple[CompletionResponse, bool, Optional[str]]:
        """
        Check quality score against threshold. If below, escalate to reference model.
        Returns (final_response, was_escalated, escalation_reason).
        """
        if not allow_escalation or not settings.auto_escalation_enabled:
            return initial_response, False, None

        if quality_score >= quality_threshold:
            return initial_response, False, None

        reason = (
            f"Quality score {quality_score:.2f} fell below task threshold {quality_threshold:.2f} "
            f"on model '{initial_response.model}'."
        )
        logger.warning(f"Triggering automatic escalation: {reason}")

        reference_model = registry.get_reference_model()
        if reference_model.name == initial_response.model:
            # Already using the highest tier / reference model
            return initial_response, False, f"Below threshold ({quality_score:.2f}), but already at reference tier."

        try:
            escalated_res = await provider_manager.execute_completion(
                model_name=reference_model.name,
                prompt=prompt,
                system_prompt=system_prompt,
                json_mode=json_mode,
            )
            escalated_res.metadata["escalation_reason"] = reason
            escalated_res.metadata["original_model"] = initial_response.model
            logger.info(f"Escalation successful. New model: {escalated_res.model}")
            return escalated_res, True, reason
        except Exception as e:
            logger.error(f"Escalation to {reference_model.name} failed: {e}. Returning original response.")
            return initial_response, False, f"Escalation failed: {e}"


escalation_manager = EscalationManager()
