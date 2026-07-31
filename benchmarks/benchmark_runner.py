"""
Automated Benchmark Runner for LLM Cost Autopilot.

Runs standard evaluation suites across registered models and task categories,
measuring token throughput, quality scores, and cost efficiency. Saves structured
JSON and Markdown benchmark reports to reports/.
"""

import json
import time
import logging
import asyncio
from pathlib import Path
from typing import Dict, Any, List

from app.registry.model_registry import registry
from app.providers.provider_manager import provider_manager
from app.evaluation.evaluator import quality_evaluator
from app.config.settings import settings

logger = logging.getLogger(__name__)

BENCHMARK_PROMPTS = [
    {"prompt": "Correct this grammar: She don't like going to work.", "task": "grammar", "reference": "She doesn't like going to work."},
    {"prompt": "Translate to Spanish: Hello, welcome to our platform.", "task": "translation", "reference": "Hola, bienvenido a nuestra plataforma."},
    {"prompt": "Summarize in one sentence: Microservices decouple monolithic applications into independent services.", "task": "summarization", "reference": "Microservices break monoliths into modular services."},
    {"prompt": "Write a Python function to reverse a string.", "task": "coding", "reference": "def reverse_string(s): return s[::-1]"},
    {"prompt": "Analyze Section 4.2 of the contract for contradictory liability caps.", "task": "legal", "reference": "Section 4.2 contains contradictory liability caps."},
]


class BenchmarkRunner:
    """
    Executes automated benchmarks and generates performance reports.
    """

    @classmethod
    async def run_suite(cls) -> Dict[str, Any]:
        """
        Run benchmark prompts across all registered models and record latency, tokens, and quality.
        """
        models = registry.list_models()
        results: Dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "models_tested": len(models),
            "prompts_tested": len(BENCHMARK_PROMPTS),
            "metrics_by_model": {},
        }

        for model_spec in models:
            model_name = model_spec.name
            logger.info(f"Running benchmark suite for model: {model_name}")
            total_latency = 0.0
            total_quality = 0.0
            total_tokens = 0
            success_count = 0

            for test_case in BENCHMARK_PROMPTS:
                try:
                    res = await provider_manager.execute_completion(
                        model_name=model_name,
                        prompt=test_case["prompt"],
                    )
                    eval_res = quality_evaluator.evaluate(
                        output_text=res.text,
                        task_category=test_case["task"],
                        reference_text=test_case.get("reference"),
                    )
                    total_latency += res.latency_ms
                    total_quality += eval_res["quality_score"]
                    total_tokens += res.output_tokens
                    success_count += 1
                except Exception as e:
                    logger.error(f"Benchmark error on {model_name}: {e}")

            if success_count > 0:
                avg_lat = total_latency / success_count
                avg_qual = total_quality / success_count
                tps = (total_tokens / (total_latency / 1000.0)) if total_latency > 0 else 0.0
            else:
                avg_lat, avg_qual, tps = 0.0, 0.0, 0.0

            results["metrics_by_model"][model_name] = {
                "quality_tier": model_spec.quality_tier,
                "avg_latency_ms": round(avg_lat, 2),
                "avg_quality_score": round(avg_qual, 3),
                "token_speed_tps": round(tps, 2),
                "estimated_input_cost_per_m": model_spec.input_cost_per_m_tokens,
                "estimated_output_cost_per_m": model_spec.output_cost_per_m_tokens,
            }

        # Save to reports/
        reports_dir = Path(settings.models_registry_file).parent.parent.parent / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        out_file = reports_dir / "latest_benchmark.json"

        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Saved benchmark report to {out_file}.")
        return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(BenchmarkRunner.run_suite())
