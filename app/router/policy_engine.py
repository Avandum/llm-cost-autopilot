"""
Declarative Policy Engine for LLM Cost Autopilot.

Loads routing rules from routing_policy.yaml and evaluates model preferences,
cost budgets, fallback chains, and capability requirements per task category.
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

from app.config.settings import settings

logger = logging.getLogger(__name__)


class TaskPolicyRule(BaseModel):
    """
    Routing policy rule for a specific task category.
    """
    preferred_models: Dict[str, str] = Field(default_factory=dict)
    max_cost_per_m_input: Optional[float] = None
    requires_json_capable: bool = False
    requires_tool_capable: bool = False
    quality_threshold: float = 0.70
    allow_escalation: bool = True
    description: str = ""


class PolicyEngine:
    """
    Evaluates declarative routing rules against analyzed requests.
    """

    def __init__(self, policy_file: Optional[str] = None):
        self.policy_file = policy_file or settings.routing_policy_file
        self.default_fallback_chain: List[str] = []
        self.default_max_latency_ms: float = 10000.0
        self.default_quality_threshold: float = 0.70
        self.default_allow_escalation: bool = True
        self.task_policies: Dict[str, TaskPolicyRule] = {}
        self.load_policy_file()

    def load_policy_file(self) -> None:
        """
        Load YAML policy definitions.
        """
        path = Path(self.policy_file)
        if not path.exists():
            logger.warning(f"Routing policy file {self.policy_file} not found. Using defaults.")
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

            defaults = data.get("default_policy", {})
            self.default_fallback_chain = defaults.get("fallback_chain", ["gemma3:4b", "llama3.2", "qwen2.5:7b-instruct"])
            self.default_max_latency_ms = defaults.get("max_latency_ms", 10000.0)
            self.default_quality_threshold = defaults.get("quality_threshold", 0.70)
            self.default_allow_escalation = defaults.get("allow_escalation", True)

            tasks_data = data.get("task_policies", {})
            self.task_policies.clear()
            for task_name, t_data in tasks_data.items():
                self.task_policies[task_name] = TaskPolicyRule(**t_data)

            logger.info(f"Loaded policies for {len(self.task_policies)} task categories.")
        except Exception as e:
            logger.error(f"Failed to load routing policy from {self.policy_file}: {e}")

    def get_task_policy(self, task_category: str) -> TaskPolicyRule:
        """
        Retrieve policy rule for a task category, or fallback to general default rule.
        """
        return self.task_policies.get(task_category, TaskPolicyRule())

    def get_preferred_model(self, task_category: str, complexity_level: str) -> Optional[str]:
        """
        Get preferred model name for given task and complexity level.
        """
        policy = self.get_task_policy(task_category)
        return policy.preferred_models.get(complexity_level)

    def get_fallback_chain(self) -> List[str]:
        """
        Get system default fallback model chain.
        """
        return list(self.default_fallback_chain)


# Singleton instance
policy_engine = PolicyEngine()
