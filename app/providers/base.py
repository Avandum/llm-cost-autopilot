"""
Base abstract class and response schemas for LLM providers.

Defines unified provider interfaces for completion, streaming, token counting,
and health diagnostics across local open-source models and extensible plugins.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, AsyncIterator, List
from pydantic import BaseModel, Field
import time


class CompletionResponse(BaseModel):
    """
    Standardized completion response returned by any LLM provider.
    """
    text: str = Field(..., description="Generated text output")
    model: str = Field(..., description="Name of the model that generated output")
    provider: str = Field("ollama", description="Provider identifier")
    latency_ms: float = Field(0.0, description="Total inference latency in milliseconds")
    input_tokens: int = Field(0, description="Number of input prompt tokens")
    output_tokens: int = Field(0, description="Number of generated output tokens")
    finish_reason: str = Field("stop", description="Finish reason (stop, length, error)")
    is_simulated: bool = Field(False, description="True if generated via fallback simulation")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional provider metadata")


class StreamChunk(BaseModel):
    """
    Single chunk for streaming responses.
    """
    text: str
    is_done: bool = False
    finish_reason: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0


class BaseProvider(ABC):
    """
    Abstract base class for LLM providers.
    """

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    async def complete(
        self,
        model: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> CompletionResponse:
        """
        Execute synchronous/non-streaming completion for a given prompt and model.
        """
        pass

    @abstractmethod
    async def stream_complete(
        self,
        model: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> AsyncIterator[StreamChunk]:
        """
        Execute streaming completion yielding StreamChunk items.
        """
        pass

    @abstractmethod
    async def check_health(self) -> bool:
        """
        Check if the provider endpoint is healthy and reachable.
        """
        pass

    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text using standard word/character heuristic (1 token ~= 4 chars).
        """
        if not text:
            return 0
        return max(1, int(len(text) / 4.0))
