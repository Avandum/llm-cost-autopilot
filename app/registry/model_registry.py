"""
Dynamic Model Registry for LLM Cost Autopilot.

Loads, manages, and queries open-source models with configurable enterprise metadata.
Supports filtering by capabilities, latency, context window, RAM, and cost optimization,
as well as dynamic pricing updates and canary routing flags.
"""

import yaml
from pathlib import Path
from typing import List, Optional, Dict, Any
import logging

from app.registry.models import ModelSpec, ModelPricingUpdate
from app.config.settings import settings

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Registry managing available LLM models and their enterprise metadata.
    """

    def __init__(self, registry_file: Optional[str] = None):
        self.registry_file = registry_file or settings.models_registry_file
        self.models: Dict[str, ModelSpec] = {}
        self.load_from_yaml()

    def load_from_yaml(self) -> None:
        """
        Load models from YAML registry file.
        """
        path = Path(self.registry_file)
        if not path.exists():
            logger.warning(f"Model registry file {self.registry_file} not found. Initializing empty registry.")
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

            models_list = data.get("models", [])
            self.models.clear()
            for m_data in models_list:
                spec = ModelSpec(**m_data)
                self.models[spec.name] = spec
            logger.info(f"Loaded {len(self.models)} models into ModelRegistry.")
        except Exception as e:
            logger.error(f"Failed to load model registry from {self.registry_file}: {e}")
            raise

    def get_model(self, name: str) -> Optional[ModelSpec]:
        """
        Retrieve a model specification by name.
        """
        return self.models.get(name)

    def list_models(self) -> List[ModelSpec]:
        """
        List all registered models.
        """
        return list(self.models.values())

    def find_capable_models(
        self,
        required_context_tokens: int = 1024,
        require_json: bool = False,
        require_tools: bool = False,
        require_vision: bool = False,
        require_streaming: bool = False,
        max_latency_ms: Optional[float] = None,
        max_ram_gb: Optional[float] = None,
        include_canary: bool = True,
    ) -> List[ModelSpec]:
        """
        Filter models that meet capability, context, latency, and RAM constraints.
        """
        candidates = []
        for model in self.models.values():
            if not include_canary and model.is_canary:
                continue
            if model.context_window < required_context_tokens:
                continue
            if not model.satisfies_capabilities(
                require_json=require_json,
                require_tools=require_tools,
                require_vision=require_vision,
                require_streaming=require_streaming,
            ):
                continue
            if max_latency_ms is not None and model.average_latency_ms > max_latency_ms:
                continue
            if max_ram_gb is not None and model.estimated_ram_gb > max_ram_gb:
                continue
            candidates.append(model)
        return candidates

    def get_cheapest_capable_model(
        self,
        candidates: List[str],
        estimated_input_tokens: int = 500,
        estimated_output_tokens: int = 250,
    ) -> Optional[ModelSpec]:
        """
        From a list of candidate model names, return the one with the lowest estimated cost.
        """
        valid_specs = [self.models[name] for name in candidates if name in self.models]
        if not valid_specs:
            return None

        # Sort by estimated total cost ascending, then latency ascending
        valid_specs.sort(
            key=lambda m: (
                m.estimate_cost(estimated_input_tokens, estimated_output_tokens),
                m.average_latency_ms,
            )
        )
        return valid_specs[0]

    def update_model_pricing(self, name: str, update: ModelPricingUpdate) -> bool:
        """
        Dynamically update enterprise pricing metadata or canary flag for a model.
        """
        model = self.models.get(name)
        if not model:
            logger.warning(f"Model {name} not found in registry for update.")
            return False

        if update.input_cost_per_m_tokens is not None:
            model.input_cost_per_m_tokens = update.input_cost_per_m_tokens
        if update.output_cost_per_m_tokens is not None:
            model.output_cost_per_m_tokens = update.output_cost_per_m_tokens
        if update.average_latency_ms is not None:
            model.average_latency_ms = update.average_latency_ms
        if update.availability is not None:
            model.availability = update.availability
        if update.is_canary is not None:
            model.is_canary = update.is_canary

        logger.info(f"Updated metadata for model {name}: {model}")
        return True

    def get_reference_model(self) -> ModelSpec:
        """
        Get the configured reference model for quality evaluation, fallback to highest tier.
        """
        ref_name = settings.reference_evaluator_model
        if ref_name in self.models:
            return self.models[ref_name]
        # Fallback to model with highest quality tier or cost
        sorted_models = sorted(self.models.values(), key=lambda m: m.input_cost_per_m_tokens, reverse=True)
        if sorted_models:
            return sorted_models[0]
        raise ValueError("Registry is empty. Cannot determine reference model.")


# Singleton instance
registry = ModelRegistry()
