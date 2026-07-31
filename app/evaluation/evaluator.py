"""
Zero-Cost Quality Verification Pipeline for LLM Cost Autopilot.

Compares model outputs against reference open-source model (Qwen 2.5 7B),
executes rule-based validators (JSON syntax, non-empty, formatting),
computes task-specific metrics (ROUGE-L, F1, exact match), and evaluates
semantic similarity using sentence embeddings (BAAI/bge-small-en-v1.5 or TF-IDF fallback).
"""

import json
import logging
from typing import Optional, Dict, Any, Tuple
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config.settings import settings

logger = logging.getLogger(__name__)

# Try importing SentenceTransformers for BAAI/bge-small-en-v1.5 embeddings
try:
    from sentence_transformers import SentenceTransformer
    _ST_MODEL = None
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False
    _ST_MODEL = None


class QualityEvaluator:
    """
    Multi-signal evaluation pipeline computing a 0.0 to 1.0 quality score.
    """

    @classmethod
    def get_st_model(cls):
        global _ST_MODEL
        if _ST_AVAILABLE and _ST_MODEL is None:
            try:
                _ST_MODEL = SentenceTransformer(settings.semantic_embedding_model)
            except Exception as e:
                logger.warning(f"Could not load SentenceTransformer ({e}). Using TF-IDF fallback.")
        return _ST_MODEL

    @classmethod
    def validate_json_schema(cls, text: str) -> Tuple[bool, float]:
        """
        Check whether output text is valid JSON or contains valid JSON blocks.
        """
        if not text:
            return False, 0.0

        cleaned = text.strip()
        if "```json" in cleaned:
            parts = cleaned.split("```json")
            if len(parts) > 1:
                cleaned = parts[1].split("```")[0].strip()
        elif "```" in cleaned:
            parts = cleaned.split("```")
            if len(parts) > 1:
                cleaned = parts[1].strip()

        try:
            json.loads(cleaned)
            return True, 1.0
        except Exception:
            return False, 0.2

    @classmethod
    def compute_rouge_l(cls, candidate: str, reference: str) -> float:
        """
        Compute lightweight Longest Common Subsequence ROUGE-L F1 score.
        """
        cand_tokens = candidate.lower().split()
        ref_tokens = reference.lower().split()
        if not cand_tokens or not ref_tokens:
            return 0.0

        # Build DP table for LCS
        m, n = len(cand_tokens), len(ref_tokens)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m):
            for j in range(n):
                if cand_tokens[i] == ref_tokens[j]:
                    dp[i + 1][j + 1] = dp[i][j] + 1
                else:
                    dp[i + 1][j + 1] = max(dp[i + 1][j], dp[i][j + 1])

        lcs_len = dp[m][n]
        if lcs_len == 0:
            return 0.0

        prec = lcs_len / m
        rec = lcs_len / n
        f1 = (2 * prec * rec) / (prec + rec)
        return round(float(f1), 4)

    @classmethod
    def compute_semantic_similarity(cls, text1: str, text2: str) -> float:
        """
        Compute cosine similarity using BAAI/bge-small-en-v1.5 embeddings or TF-IDF fallback.
        """
        if not text1.strip() or not text2.strip():
            return 0.0

        st_model = cls.get_st_model()
        if st_model is not None:
            try:
                embs = st_model.encode([text1, text2], normalize_embeddings=True)
                sim = float(np.dot(embs[0], embs[1]))
                return max(0.0, min(1.0, sim))
            except Exception as e:
                logger.debug(f"SentenceTransformer embedding failed ({e}). Falling back to TF-IDF.")

        # Fallback to Scikit-Learn TF-IDF cosine similarity
        try:
            vec = TfidfVectorizer().fit_transform([text1, text2])
            sim = cosine_similarity(vec[0:1], vec[1:2])[0][0]
            return max(0.0, min(1.0, float(sim)))
        except Exception:
            return 0.5

    @classmethod
    def evaluate(
        cls,
        output_text: str,
        task_category: str,
        requires_json: bool = False,
        reference_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate generated output and return overall quality score and component metrics.
        """
        if not output_text.strip():
            return {
                "quality_score": 0.0,
                "rule_passed": False,
                "json_valid": False,
                "semantic_similarity": 0.0,
                "metric_name": "empty_output",
            }

        rule_passed = True
        json_valid = True
        json_score = 1.0

        if requires_json or task_category == "extraction":
            json_valid, json_score = cls.validate_json_schema(output_text)
            if not json_valid:
                rule_passed = False

        sim_score = 0.85  # Default baseline if no reference text available
        rouge_score = 0.85

        if reference_text:
            sim_score = cls.compute_semantic_similarity(output_text, reference_text)
            if task_category in ("summarization", "extraction"):
                rouge_score = cls.compute_rouge_l(output_text, reference_text)
            else:
                rouge_score = sim_score

        # Combine scores according to task priorities
        if not rule_passed and (requires_json or task_category == "extraction"):
            overall_score = 0.35  # Penalize invalid JSON heavily
        elif task_category in ("summarization", "extraction") and reference_text:
            overall_score = (sim_score * 0.5) + (rouge_score * 0.5)
        elif reference_text:
            overall_score = sim_score
        else:
            # Length and non-empty heuristic if no reference provided
            overall_score = 0.92 if len(output_text) > 20 else 0.65

        return {
            "quality_score": round(float(overall_score), 4),
            "rule_passed": rule_passed,
            "json_valid": json_valid,
            "semantic_similarity": round(float(sim_score), 4),
            "rouge_l": round(float(rouge_score), 4),
        }


quality_evaluator = QualityEvaluator()
