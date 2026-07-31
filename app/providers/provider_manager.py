"""
Provider Manager and automatic failover orchestration.

Manages LLM provider instances, tracks circuit breaker health states,
and automatically fails over to fallback models when a provider or model
is unhealthy or times out.
"""

import logging
from typing import Dict, List, Optional, Any

from app.providers.base import BaseProvider, CompletionResponse
from app.providers.ollama_provider import OllamaProvider
from app.providers.circuit_breaker import CircuitBreaker
from app.registry.models import ProviderHealth
from app.registry.model_registry import registry

logger = logging.getLogger(__name__)


class ProviderManager:
    """
    Manages active providers and handles automatic failover and circuit breaker tracking.
    """

    def __init__(self):
        self.providers: Dict[str, BaseProvider] = {}
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        self._initialize_providers()

    def _initialize_providers(self) -> None:
        """
        Initialize default providers and circuit breakers for registered models.
        """
        ollama = OllamaProvider()
        self.providers[ollama.name] = ollama

        for model_spec in registry.list_models():
            cb_key = f"{model_spec.provider}:{model_spec.name}"
            self.circuit_breakers[cb_key] = CircuitBreaker(name=cb_key)

    def get_circuit_breaker(self, provider_name: str, model_name: str) -> CircuitBreaker:
        cb_key = f"{provider_name}:{model_name}"
        if cb_key not in self.circuit_breakers:
            self.circuit_breakers[cb_key] = CircuitBreaker(name=cb_key)
        return self.circuit_breakers[cb_key]

    async def execute_completion(
        self,
        model_name: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        json_mode: bool = False,
        fallback_chain: Optional[List[str]] = None,
    ) -> CompletionResponse:
        """
        Execute completion on the specified model, failing over to fallback chain if unhealthy.
        """
        candidate_models = [model_name]
        if fallback_chain:
            for fb in fallback_chain:
                if fb not in candidate_models:
                    candidate_models.append(fb)

        last_error = None
        for candidate in candidate_models:
            spec = registry.get_model(candidate)
            if not spec:
                logger.warning(f"Model '{candidate}' not in registry. Skipping.")
                continue

            provider = self.providers.get(spec.provider)
            if not provider:
                logger.warning(f"Provider '{spec.provider}' not registered. Skipping.")
                continue

            cb = self.get_circuit_breaker(spec.provider, candidate)
            if not cb.allow_request():
                logger.warning(f"Circuit breaker OPEN for {spec.provider}:{candidate}. Trying next fallback.")
                continue

            try:
                res = await provider.complete(
                    model=candidate,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    json_mode=json_mode,
                )
                cb.record_success()
                return res
            except Exception as e:
                logger.error(f"Inference error on {spec.provider}:{candidate}: {e}")
                cb.record_failure()
                last_error = e

        raise RuntimeError(f"All candidate models failed or circuit breakers OPEN. Last error: {last_error}")

    async def get_provider_health_reports(self) -> List[ProviderHealth]:
        """
        Return health and circuit breaker state for all registered models.
        """
        reports = []
        for model_spec in registry.list_models():
            cb = self.get_circuit_breaker(model_spec.provider, model_spec.name)
            status_map = {
                "closed": "healthy",
                "half-open": "degraded",
                "open": "circuit_open",
            }
            status_str = status_map.get(cb.get_state(), "degraded")
            if cb.failure_count > 0 and cb.get_state() == "closed":
                status_str = "degraded"

            reports.append(
                ProviderHealth(
                    provider=model_spec.provider,
                    model_name=model_spec.name,
                    status=status_str,
                    error_count=cb.failure_count,
                    average_latency_ms=model_spec.average_latency_ms,
                    circuit_breaker_state=cb.get_state(),
                )
            )
        return reports


# Singleton ProviderManager
provider_manager = ProviderManager()
