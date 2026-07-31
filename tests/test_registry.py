"""
Unit tests for ModelRegistry and ModelSpec capabilities and pricing.
"""

from app.registry.model_registry import registry
from app.registry.models import ModelPricingUpdate


def test_registry_list_models():
    models = registry.list_models()
    assert len(models) >= 4
    model_names = [m.name for m in models]
    assert "gemma3:4b" in model_names
    assert "llama3.2" in model_names
    assert "qwen2.5:7b-instruct" in model_names


def test_model_capabilities_filtering():
    capable_json = registry.find_capable_models(require_json=True)
    assert len(capable_json) >= 3

    capable_tools = registry.find_capable_models(require_tools=True)
    tool_names = [m.name for m in capable_tools]
    assert "llama3.2" in tool_names or "qwen2.5:7b-instruct" in tool_names
    assert "gemma3:4b" not in tool_names


def test_model_cost_estimation():
    spec = registry.get_model("gemma3:4b")
    assert spec is not None
    cost = spec.estimate_cost(input_tokens=1_000_000, output_tokens=1_000_000)
    assert round(cost, 4) == round(spec.input_cost_per_m_tokens + spec.output_cost_per_m_tokens, 4)


def test_dynamic_pricing_update():
    orig_spec = registry.get_model("gemma3:4b")
    orig_input_cost = orig_spec.input_cost_per_m_tokens

    update = ModelPricingUpdate(input_cost_per_m_tokens=0.07)
    success = registry.update_model_pricing("gemma3:4b", update)
    assert success is True
    assert registry.get_model("gemma3:4b").input_cost_per_m_tokens == 0.07

    # Revert back
    registry.update_model_pricing("gemma3:4b", ModelPricingUpdate(input_cost_per_m_tokens=orig_input_cost))
