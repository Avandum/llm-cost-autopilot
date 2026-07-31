"""
Unit tests for CircuitBreaker states and ProviderManager failover.
"""

import pytest
from app.providers.circuit_breaker import CircuitBreaker, CircuitState
from app.providers.provider_manager import provider_manager


def test_circuit_breaker_transitions():
    cb = CircuitBreaker(name="test:model", failure_threshold=2, recovery_time_seconds=1.0)
    assert cb.get_state() == "closed"
    assert cb.allow_request() is True

    cb.record_failure()
    assert cb.get_state() == "closed"

    cb.record_failure()
    assert cb.get_state() == "open"
    assert cb.allow_request() is False


@pytest.mark.asyncio
async def test_provider_manager_completion_fallback():
    res = await provider_manager.execute_completion(
        model_name="gemma3:4b",
        prompt="Hello, world!",
        fallback_chain=["llama3.2", "qwen2.5:7b-instruct"],
    )
    assert res.text is not None
    assert len(res.text) > 0
    assert res.model in ("gemma3:4b", "llama3.2", "qwen2.5:7b-instruct")
