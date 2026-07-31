"""
Prometheus Metrics Exporter for LLM Cost Autopilot.

Exports operational metrics for monitoring in Prometheus and Grafana:
total requests, cost saved in USD, latency distribution, escalation rate, and model usage.
"""

from prometheus_client import Counter, Histogram, Gauge

LLM_REQUESTS_TOTAL = Counter(
    "llm_requests_total",
    "Total number of LLM completion requests processed",
    ["task_category", "chosen_model", "status"],
)

LLM_COST_SAVED_USD_TOTAL = Counter(
    "llm_cost_saved_usd_total",
    "Total USD cost saved compared to reference baseline model",
    ["task_category", "chosen_model"],
)

LLM_REQUEST_LATENCY_SECONDS = Histogram(
    "llm_request_latency_seconds",
    "Request inference latency in seconds",
    ["chosen_model"],
    buckets=(0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
)

LLM_ESCALATIONS_TOTAL = Counter(
    "llm_escalations_total",
    "Total number of requests escalated to higher-tier model due to quality",
    ["chosen_model", "reason"],
)

LLM_MODEL_SELECTION_TOTAL = Counter(
    "llm_model_selection_total",
    "Number of times each model was selected by the router",
    ["chosen_model", "complexity_level"],
)

LLM_PROVIDER_HEALTH_STATUS = Gauge(
    "llm_provider_health_status",
    "Provider health status (1 = healthy, 0 = unhealthy/circuit open)",
    ["provider", "model_name"],
)


def record_request_metrics(
    task_category: str,
    chosen_model: str,
    complexity_level: str,
    latency_ms: float,
    cost_saved_usd: float,
    was_escalated: bool,
    escalation_reason: str = "",
    status: str = "success",
) -> None:
    """
    Record metrics for a completed completion request.
    """
    LLM_REQUESTS_TOTAL.labels(
        task_category=task_category,
        chosen_model=chosen_model,
        status=status,
    ).inc()

    LLM_MODEL_SELECTION_TOTAL.labels(
        chosen_model=chosen_model,
        complexity_level=complexity_level,
    ).inc()

    LLM_COST_SAVED_USD_TOTAL.labels(
        task_category=task_category,
        chosen_model=chosen_model,
    ).inc(cost_saved_usd)

    LLM_REQUEST_LATENCY_SECONDS.labels(chosen_model=chosen_model).observe(
        latency_ms / 1000.0
    )

    if was_escalated:
        LLM_ESCALATIONS_TOTAL.labels(
            chosen_model=chosen_model,
            reason=escalation_reason or "quality_below_threshold",
        ).inc()
