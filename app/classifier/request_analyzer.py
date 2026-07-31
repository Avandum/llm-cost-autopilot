"""
Unified Request Analyzer for LLM Cost Autopilot.

Extracts multiple routing signals from incoming user requests: prompt length,
task category, estimated reasoning complexity, structured output requirements,
context size, and latency sensitivity.
"""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field

from app.classifier.task_classifier import task_classifier
from app.classifier.complexity_estimator import complexity_estimator


class AnalyzedRequest(BaseModel):
    """
    Unified analysis of a user prompt containing all signals required by the Policy Engine.
    """
    prompt: str = Field(..., description="Raw user prompt")
    system_prompt: Optional[str] = Field(None, description="Optional system prompt")
    prompt_length_chars: int = 0
    estimated_input_tokens: int = 0
    task_category: str = "conversational"
    task_confidence: float = 0.5
    complexity_level: str = "Simple"  # Simple, Medium, Hard, Expert
    complexity_score: float = 0.1
    required_context_tokens: int = 2048
    requires_json: bool = False
    requires_tools: bool = False
    requires_vision: bool = False
    requires_streaming: bool = True
    max_latency_ms: Optional[float] = None
    cost_budget_usd: Optional[float] = None


class RequestAnalyzer:
    """
    Analyzes user prompts and produces structured AnalyzedRequest objects.
    """

    @classmethod
    def analyze(
        cls,
        prompt: str,
        system_prompt: Optional[str] = None,
        require_json: bool = False,
        require_tools: bool = False,
        require_vision: bool = False,
        require_streaming: bool = True,
        max_latency_ms: Optional[float] = None,
        cost_budget_usd: Optional[float] = None,
    ) -> AnalyzedRequest:
        """
        Analyze prompt and extract task category, complexity, and resource requirements.
        """
        full_text = f"{system_prompt or ''}\n{prompt}".strip()
        length_chars = len(full_text)
        est_tokens = max(1, int(length_chars / 4.0))

        task_cat, task_conf = task_classifier.predict_task(full_text)
        comp_level, comp_score = complexity_estimator.estimate_complexity(full_text)

        # Automatically flag JSON or tool requirement if mentioned in prompt
        p_lower = full_text.lower()
        if "json" in p_lower or "structured format" in p_lower:
            require_json = True
        if "tool" in p_lower or "function call" in p_lower:
            require_tools = True

        # Ensure required context covers input tokens + estimated output buffer
        req_context = max(2048, est_tokens + 1024)

        return AnalyzedRequest(
            prompt=prompt,
            system_prompt=system_prompt,
            prompt_length_chars=length_chars,
            estimated_input_tokens=est_tokens,
            task_category=task_cat,
            task_confidence=task_conf,
            complexity_level=comp_level,
            complexity_score=comp_score,
            required_context_tokens=req_context,
            requires_json=require_json,
            requires_tools=require_tools,
            requires_vision=require_vision,
            requires_streaming=require_streaming,
            max_latency_ms=max_latency_ms,
            cost_budget_usd=cost_budget_usd,
        )


request_analyzer = RequestAnalyzer()
