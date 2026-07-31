"""
Pydantic Request and Response Schemas for LLM Cost Autopilot API.

Defines schemas for completion requests, router decisions, quality verification,
analytics stats, provider health, and dynamic policy updates.
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field


class CompletionRequest(BaseModel):
    """
    Request payload for POST /v1/completions.
    """
    prompt: str = Field(..., description="User prompt text", min_length=1)
    system_prompt: Optional[str] = Field(None, description="Optional system instructions")
    max_tokens: int = Field(1024, description="Maximum tokens to generate", ge=1, le=8192)
    temperature: float = Field(0.7, description="Sampling temperature", ge=0.0, le=2.0)
    json_mode: bool = Field(False, description="Whether to enforce JSON structured output")
    max_latency_ms: Optional[float] = Field(None, description="Maximum acceptable latency in ms")
    cost_budget_usd: Optional[float] = Field(None, description="Maximum acceptable cost in USD")
    allow_escalation: bool = Field(True, description="Whether to allow automatic quality escalation")
    canary_traffic_percentage: float = Field(0.0, description="Percentage of traffic to route to canary model", ge=0.0, le=100.0)
    canary_model_name: Optional[str] = Field(None, description="Name of canary model for A/B testing")


class CompletionResponsePayload(BaseModel):
    """
    Response payload for POST /v1/completions including routing and savings metadata.
    """
    request_id: str
    response_text: str
    selected_model: str
    routing_reason: str
    task_category: str
    complexity_level: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    quality_score: float
    was_escalated: bool
    escalation_reason: Optional[str] = None
    estimated_cost_usd: float
    baseline_cost_usd: float
    estimated_savings_usd: float
    savings_percentage: float
    is_simulated: bool = False


class FeedbackRequest(BaseModel):
    """
    Request payload for logging user feedback to improve routing.
    """
    request_id: str
    user_feedback_score: float = Field(..., description="Feedback score (1.0 = good, 0.0 = bad)", ge=0.0, le=1.0)
    corrected_model: Optional[str] = None
    comments: Optional[str] = None


class ReplayRequest(BaseModel):
    """
    Request payload for POST /v1/replay.
    """
    request_id_or_hash: str = Field(..., description="Request ID or prompt hash to replay")


class PolicyUpdateRequest(BaseModel):
    """
    Request payload for PUT /v1/router to dynamically update policy settings.
    """
    task_category: str
    preferred_models: Optional[Dict[str, str]] = None
    max_cost_per_m_input: Optional[float] = None
    quality_threshold: Optional[float] = None
    allow_escalation: Optional[bool] = None
