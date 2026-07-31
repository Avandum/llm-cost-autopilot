"""
Settings and configuration management for LLM Cost Autopilot.

This module loads application settings from environment variables and provides
default configurations for database, Ollama connection, routing policies,
cost baselines, and quality evaluation thresholds.
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


class Settings(BaseSettings):
    """
    Application-wide settings for LLM Cost Autopilot.
    """
    model_config = SettingsConfigDict(
        env_prefix="AUTOPILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App Metadata
    app_name: str = "LLM Cost Autopilot"
    app_version: str = "1.0.0"
    environment: str = "development"
    debug: bool = True

    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    api_prefix: str = "/v1"

    # Database
    db_path: str = str(BASE_DIR / "llm_autopilot.db")
    db_url: str = f"sqlite:///{db_path}"

    # Ollama Local Provider Configuration
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout_seconds: float = 30.0
    simulation_mode_fallback: bool = True  # Automatically fall back to simulated inference if Ollama is unreachable

    # Config File Paths
    routing_policy_file: str = str(CONFIG_DIR / "routing_policy.yaml")
    models_registry_file: str = str(CONFIG_DIR / "models_registry.yaml")
    seed_prompts_file: str = str(BASE_DIR / "datasets" / "seed_prompts.json")

    # Cost Baseline (e.g., GPT-4o pricing for ROI savings comparison)
    # Price per 1,000,000 tokens in USD
    baseline_reference_model: str = "GPT-4o"
    baseline_input_cost_per_m_tokens: float = 2.50
    baseline_output_cost_per_m_tokens: float = 10.00

    # Quality Verification & Escalation Thresholds
    reference_evaluator_model: str = "qwen2.5:7b-instruct"
    default_quality_threshold: float = 0.70  # Below 0.70 triggers escalation
    auto_escalation_enabled: bool = True
    semantic_embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Circuit Breaker Defaults
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_recovery_time_seconds: float = 60.0

    @classmethod
    def get_settings(cls) -> "Settings":
        """
        Return cached or new instance of Settings.
        """
        return cls()


settings = Settings.get_settings()
