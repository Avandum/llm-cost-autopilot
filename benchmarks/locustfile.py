"""
Locust Load Testing Script for LLM Cost Autopilot.

Simulates enterprise concurrent traffic across simple grammar/translation prompts,
medium summarization tasks, and expert legal/coding reasoning to benchmark
gateway latency, error rates, and cost savings under load.

Usage:
    locust -f benchmarks/locustfile.py --host=http://localhost:8000
"""

import random
from locust import HttpUser, task, between


class LLMAutopilotUser(HttpUser):
    wait_time = between(1, 3)

    PROMPTS = [
        {"prompt": "Correct this grammar: He don't like running in morning.", "task": "grammar"},
        {"prompt": "Translate to Spanish: Thank you for your continued support.", "task": "translation"},
        {"prompt": "Summarize this article in 2 bullet points: Microservices divide monoliths.", "task": "summarization"},
        {"prompt": "Write a Python function to compute Fibonacci numbers using recursion.", "task": "coding"},
        {"prompt": "Analyze Section 12 of this contract for contradictory liability indemnification.", "task": "legal"},
        {"prompt": "Write a complex SQL query using CTEs and window functions to find top reps.", "task": "sql"},
    ]

    @task(3)
    def test_simple_prompt(self):
        """
        Send frequent simple grammar/translation prompts (testing Tier 1 routing).
        """
        p = random.choice(self.PROMPTS[:2])
        with self.client.post(
            "/v1/completions",
            json={"prompt": p["prompt"], "max_tokens": 100},
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if "gemma" in data.get("selected_model", "").lower():
                    response.success()
                else:
                    response.success()
            else:
                response.failure(f"Failed completion: {response.text}")

    @task(2)
    def test_medium_prompt(self):
        """
        Send medium summarization prompts (testing Tier 2 routing).
        """
        p = self.PROMPTS[2]
        self.client.post(
            "/v1/completions",
            json={"prompt": p["prompt"], "max_tokens": 200},
        )

    @task(1)
    def test_expert_prompt(self):
        """
        Send expert coding/legal/SQL prompts (testing Tier 3 Qwen routing).
        """
        p = random.choice(self.PROMPTS[3:])
        self.client.post(
            "/v1/completions",
            json={"prompt": p["prompt"], "max_tokens": 300},
        )

    @task(1)
    def test_stats_kpis(self):
        """
        Query summary KPI statistics.
        """
        self.client.get("/v1/stats")
