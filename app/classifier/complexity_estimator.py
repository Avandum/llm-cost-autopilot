"""
Complexity Estimator for LLM Cost Autopilot.

Analyzes user prompts using heuristic features (token count, reasoning keywords,
specialized legal/financial/math/coding vocabulary, and structure) to classify
task difficulty into Simple, Medium, Hard, or Expert.
"""

import re
from typing import Tuple


class ComplexityEstimator:
    """
    Estimates prompt reasoning complexity and returns difficulty level with numeric score.
    """

    REASONING_KEYWORDS = {
        "step by step", "explain why", "prove", "analyze", "evaluate",
        "compare and contrast", "deduce", "implications", "derive",
        "contradiction", "trade-offs", "architect", "optimize",
    }
    EXPERT_KEYWORDS = {
        "contradictory clause", "indemnification", "gaap compliance",
        "eigenvalue", "window function", "cte", "recursive", "concurrency",
        "liability cap", "statutory", "audit report", "solvency",
    }

    @classmethod
    def estimate_complexity(cls, prompt: str) -> Tuple[str, float]:
        """
        Estimate prompt complexity level and continuous score (0.0 to 1.0).
        """
        p_lower = prompt.lower()
        score = 0.1  # Base score

        # Length contribution (up to +0.3)
        char_len = len(prompt)
        if char_len > 1500:
            score += 0.3
        elif char_len > 600:
            score += 0.2
        elif char_len > 200:
            score += 0.1

        # Reasoning keyword matches (up to +0.3)
        reasoning_hits = sum(1 for k in cls.REASONING_KEYWORDS if k in p_lower)
        score += min(0.3, reasoning_hits * 0.1)

        # Expert domain vocabulary matches (up to +0.3)
        expert_hits = sum(1 for k in cls.EXPERT_KEYWORDS if k in p_lower)
        score += min(0.3, expert_hits * 0.15)

        # Multi-question or bullet point complexity (+0.1)
        if len(re.findall(r"\b\d+\.|\?|\b(first|second|third)\b", p_lower)) >= 3:
            score += 0.1

        score = min(1.0, max(0.0, score))

        if score >= 0.75:
            level = "Expert"
        elif score >= 0.50:
            level = "Hard"
        elif score >= 0.30:
            level = "Medium"
        else:
            level = "Simple"

        return level, round(score, 2)


complexity_estimator = ComplexityEstimator()
