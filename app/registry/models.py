"""
Data schemas for models in the LLM Cost Autopilot Model Registry.

Defines Pydantic models for representing LLM specifications, pricing,
capabilities, provider health, and query filtering criteria.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class ModelCapabilities(BaseModel):
    """
    Capabilities supported by an LLM model.
    """
    supports_json: bool = False
    supports_tool_calling: bool = False
    supports_vision: bool = False
    supports_streaming: bool = True


class ModelSpec(BaseModel):
    """
    Specification and enterprise metadata for a registered LLM model.
    """
    name: str = Field(..., description="Unique model identifier (e.g., qwen2.5:7b-instruct)")
    display_name: str = Field(..., description="Human-readable model name")
    provider: str = Field("ollama", description="Provider identifier")
    quality_tier: str = Field(..., description="Quality tier (Tier 1, Tier 2, Tier 3)")
    average_latency_ms: float = Field(..., description="Average inference latency in ms")
    average_token_speed_tps: float = Field(..., description="Average token speed in tokens per second")
    context_window: int = Field(..., description="Maximum context window tokens")
    estimated_ram_gb: float = Field(..., description="RAM required in GB")
    supports_json: bool = False
    supports_tool_calling: bool = False
    supports_vision: bool = False
    supports_streaming: bool = True
    input_cost_per_m_tokens: float = Field(..., description="Cost per 1 million input tokens in USD")
    output_cost_per_m_tokens: float = Field(..., description="Cost per 1 million output tokens in USD")
    availability: float = Field(0.999, description="Historical availability score (0.0 to 1.0)")
    version: str = Field("1.0", description="Model version")
    max_tokens: int = Field(4096, description="Maximum output tokens")
    description: str = Field("", description="Model description")
    is_canary: bool = Field(False, description="Whether this model is in canary testing mode")
    tags: List[str] = Field(default_factory=list, description="Custom tags for A/B testing or canary routing")

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """
        Calculate estimated inference cost in USD for given token counts.
        """
        input_cost = (input_tokens / 1_000_000.0) * self.input_cost_per_m_tokens
        output_cost = (output_tokens / 1_000_000.0) * self.output_cost_per_m_tokens
        return input_cost + output_cost

    def satisfies_capabilities(
        self,
        require_json: bool = False,
        require_tools: bool = False,
        require_vision: bool = False,
        require_streaming: bool = False,
    ) -> bool:
        """
        Check if model satisfies the required capabilities.
        """
        if require_json and not self.supports_json:
            return False
        if require_tools and not self.supports_tool_calling:
            return False
        if require_vision and not self.supports_vision:
            return False
        if require_streaming and not self.supports_streaming:
            return False
        return True


class ProviderHealth(BaseModel):
    """
    Health and circuit breaker status for a model provider.
    """
    provider: str
    model_name: str
    status: str = "healthy"  # "healthy", "degraded", "unhealthy", "circuit_open"
    error_count: int = 0
    average_latency_ms: float = 0.0
    last_checked_timestamp: Optional[str] = None
    circuit_breaker_state: str = "closed"  # "closed" (normal), "open" (tripped), "half-open" (testing)


class ModelPricingUpdate(BaseModel):
    """
    Payload schema for dynamically updating a model's enterprise pricing metadata.
    """
    input_cost_per_m_tokens: Optional[float] = None
    output_cost_per_m_tokens: Optional[float] = None
    average_latency_ms: Optional[float] = None
    availability: Optional[float] = None
    is_canary: Optional[bool] = None
