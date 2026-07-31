"""
Unit tests for Scikit-learn TaskClassifier and ComplexityEstimator.
"""

from app.classifier.task_classifier import task_classifier
from app.classifier.complexity_estimator import complexity_estimator
from app.classifier.request_analyzer import request_analyzer


def test_task_classifier_predictions():
    grammar_task, conf = task_classifier.predict_task("Correct this grammar: He don't like apple.")
    assert grammar_task == "grammar"
    assert conf > 0.0

    translation_task, _ = task_classifier.predict_task("Translate this sentence to Urdu: hello friend")
    assert translation_task == "translation"

    sql_task, _ = task_classifier.predict_task("Write a complex SQL query with CTEs and window functions")
    assert sql_task == "sql"


def test_complexity_estimator():
    level_simple, score_simple = complexity_estimator.estimate_complexity("Hi, how are you?")
    assert level_simple in ("Simple", "Medium")
    assert 0.0 <= score_simple <= 1.0

    expert_prompt = (
        "Analyze this legal contract and identify contradictory clauses regarding liability indemnification "
        "and statutory audit solvency rules. Explain step by step why Section 4.2 violates compliance."
    )
    level_expert, score_expert = complexity_estimator.estimate_complexity(expert_prompt)
    assert level_expert in ("Hard", "Expert")
    assert score_expert >= 0.50


def test_request_analyzer():
    analyzed = request_analyzer.analyze(
        prompt="Extract structured JSON entities from this document.",
        require_json=True,
    )
    assert analyzed.requires_json is True
    assert analyzed.task_category in ("extraction", "coding", "rag", "conversational")
    assert analyzed.estimated_input_tokens > 0
