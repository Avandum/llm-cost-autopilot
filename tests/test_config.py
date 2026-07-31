"""
Unit tests for application settings and configuration.
"""

from app.config.settings import settings


def test_settings_default_values():
    assert settings.app_name == "LLM Cost Autopilot"
    assert settings.port == 8000
    assert settings.baseline_input_cost_per_m_tokens == 2.50
    assert settings.baseline_output_cost_per_m_tokens == 10.00
    assert settings.default_quality_threshold == 0.70
    assert settings.simulation_mode_fallback is True
