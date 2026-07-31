"""
Scikit-learn Task Classifier for LLM Cost Autopilot.

Classifies incoming user prompts into one of 14 enterprise task categories
using TF-IDF n-grams and SGDClassifier with modified Huber loss for confidence
estimation. Supports online/batch retraining from feedback loop data.
"""

import json
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

from app.config.settings import settings

logger = logging.getLogger(__name__)

TASK_CATEGORIES = [
    "grammar",
    "translation",
    "extraction",
    "classification",
    "summarization",
    "coding",
    "reasoning",
    "creative_writing",
    "legal",
    "financial",
    "mathematical",
    "conversational",
    "rag",
    "sql",
]


class TaskClassifier:
    """
    Text classifier mapping prompts to task categories with confidence scoring.
    """

    def __init__(self, seed_file: Optional[str] = None):
        self.seed_file = seed_file or settings.seed_prompts_file
        self.prompts: List[str] = []
        self.labels: List[str] = []
        self.pipeline: Optional[Pipeline] = None
        self._initialize_and_train()

    def _initialize_and_train(self) -> None:
        """
        Load seed dataset and train Scikit-learn pipeline.
        """
        seed_path = Path(self.seed_file)
        if seed_path.exists():
            try:
                with open(seed_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for item in data:
                    if "prompt" in item and "task" in item:
                        self.prompts.append(item["prompt"])
                        self.labels.append(item["task"])
                logger.info(f"Loaded {len(self.prompts)} seed prompts for TaskClassifier.")
            except Exception as e:
                logger.error(f"Error reading seed prompts from {self.seed_file}: {e}")

        # If empty or missing, provide minimal defaults to avoid sklearn failure
        if not self.prompts:
            self._inject_fallback_prompts()

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
            ("clf", SGDClassifier(loss="modified_huber", alpha=1e-4, random_state=42, max_iter=1000)),
        ])
        self.pipeline.fit(self.prompts, self.labels)
        logger.info("TaskClassifier training complete.")

    def _inject_fallback_prompts(self) -> None:
        """
        Inject minimal training prompts if seed file is missing.
        """
        self.prompts = [
            "correct this grammar in sentence",
            "translate to urdu language",
            "extract json entities from text",
            "classify review sentiment",
            "summarize article in bullet points",
            "write python function code",
            "solve logical reasoning problem",
            "write creative poem story",
            "legal contract contradictory clauses",
            "financial balance sheet audit report",
            "solve mathematical integral equation",
            "hello how are you today",
            "based on retrieved context answer",
            "write sql select join query",
        ]
        self.labels = [
            "grammar", "translation", "extraction", "classification",
            "summarization", "coding", "reasoning", "creative_writing",
            "legal", "financial", "mathematical", "conversational",
            "rag", "sql",
        ]

    def predict_task(self, prompt: str) -> Tuple[str, float]:
        """
        Predict task category and confidence score for an input prompt.
        """
        if not self.pipeline or not prompt.strip():
            return "conversational", 0.5

        try:
            probs = self.pipeline.predict_proba([prompt])[0]
            best_idx = np.argmax(probs)
            pred_task = self.pipeline.classes_[best_idx]
            confidence = float(probs[best_idx])
            return pred_task, confidence
        except Exception as e:
            logger.warning(f"Classification prediction error ({e}). Using conversational fallback.")
            return "conversational", 0.5

    def retrain(self, additional_prompts: List[str], additional_labels: List[str]) -> bool:
        """
        Retrain classifier incorporating new feedback loop data.
        """
        if not additional_prompts or len(additional_prompts) != len(additional_labels):
            return False

        self.prompts.extend(additional_prompts)
        self.labels.extend(additional_labels)
        try:
            self.pipeline.fit(self.prompts, self.labels)
            logger.info(f"TaskClassifier successfully retrained on {len(self.prompts)} total examples.")
            return True
        except Exception as e:
            logger.error(f"TaskClassifier retraining error: {e}")
            return False


# Singleton instance
task_classifier = TaskClassifier()
