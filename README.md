# ✈️ LLM Cost Autopilot — Enterprise AI Intelligent Routing & Cost Optimization Platform

**An enterprise-grade LLM orchestration and intelligent routing gateway that automatically selects the most cost-effective open-source language model capable of satisfying each user request—reducing LLM inference costs by up to 70–80% without sacrificing quality.**

---

## 💡 Executive Summary & ROI

Suppose an enterprise spends **$25,000 / month** on AI by sending every user query to a premium proprietary model like **GPT-4o** ($2.50 / 1M input tokens, $10.00 / 1M output tokens).

In reality, **70% of requests are simple**—such as grammar correction, short translations, or email summarization. Using GPT-4o for these tasks is costly and slow.

**LLM Cost Autopilot** transforms this workflow into an intelligent, multi-tier open-source routing architecture:
- **Simple Tasks (Grammar, Translation, Chat)** → Automatically routed to **Gemma 3 4B** (Free & Fast, ~150ms).
- **Medium Tasks (Summarization, Extraction, RAG)** → Automatically routed to **Llama 3.2 3B / Phi-3 Mini** (Balanced, ~200ms).
- **Expert Tasks (Legal Analysis, Coding, SQL, Complex Math)** → Automatically routed to **Qwen 2.5 7B Instruct** (High Accuracy, Tier-3 Open-Source Reasoning).

### Clear Enterprise ROI
- **Zero API Fees**: 100% open-source local models via Ollama.
- **70–80% Cost Reduction**: Verified in real-time on every request against standard proprietary baseline costs.
- **Audit-Ready Explanation**: Every routing decision generates an explicit `"Why This Model?"` explanation for compliance.
- **Zero Downtime Failover**: Built-in circuit breakers automatically fail over to fallback models if a provider times out.

---

## 🎯 The 5 Ws & How (What, Why, How, Where, Which)

- **WHAT is LLM Cost Autopilot?**  
  An intelligent AI proxy gateway and orchestration console that intercepts user prompts, classifies their task and reasoning complexity, and automatically selects the most cost-effective open-source model capable of generating a high-quality answer.

- **WHY do you need it?**  
  Proprietary LLMs (like GPT-4o or Claude 3.5 Sonnet) are expensive and unnecessary for routine tasks. By routing 70% of simple/medium traffic to fast, local open-source models (while reserving Tier-3 reasoning models for complex legal/coding tasks), organizations save **up to 70–80% on AI infrastructure costs** without sacrificing quality.

- **HOW does it work?**  
  1. **Analyze**: Extracts 12 routing signals (length, JSON constraints, latency budgets, domain keywords).
  2. **Classify**: A Scikit-learn `SGDClassifier` categorizes the request into one of **14 task categories** (`grammar`, `translation`, `coding`, `legal`, etc.).
  3. **Route**: A declarative YAML policy engine selects the cheapest capable model from the Model Registry.
  4. **Execute & Protect**: Completes inference via Ollama (with circuit breakers for automatic failover).
  5. **Verify**: A zero-cost evaluation pipeline checks JSON schema validity, ROUGE-L, and semantic similarity (`BAAI/bge-small-en-v1.5`), automatically escalating to Tier-3 if quality drops below threshold.

- **WHERE is it deployed?**  
  Can be deployed anywhere as a Dockerized microservice (`docker-compose up -d`) alongside your backend, exposing an OpenAI-compatible REST API (`/v1/completions`) and a sleek executive console (`http://localhost:8501`).

- **WHICH models does it support?**  
  Out of the box, it orchestrates four open-source models via Ollama:
  - **Tier 1 (Fast & Ultra-Light)**: `gemma3:4b`
  - **Tier 2 (Balanced & Structured)**: `llama3.2` (3B) and `phi3:mini` (3.8B)
  - **Tier 3 (Expert Reasoning)**: `qwen2.5:7b-instruct`
  *(Includes an offline simulation fallback mode for development and testing on machines without local GPUs).*

---

## 🏛️ System Architecture

```mermaid
graph TD
    Client[Client Application / User] -->|POST /v1/completions| Gateway[FastAPI API Gateway]
    Gateway --> Analyzer[Request Analyzer]
    Analyzer --> Classifier[Scikit-learn Task Classifier]
    Analyzer --> Complexity[Heuristic Complexity Estimator]
    Classifier --> Policy[Declarative Policy Engine]
    Complexity --> Policy
    Policy --> Router[12-Signal Intelligent Router]
    Router --> CB[Circuit Breaker / Provider Manager]
    CB -->|Tier 1 / 2 / 3| Ollama[(Ollama Local Models)]
    Ollama -->|Response| Gateway
    Gateway -->|Return Response + Routing Reason| Client
    Ollama -->|Async Task| Worker[Background Worker]
    Worker -->|Reference Comparison & ROUGE| Evaluator[Zero-Cost Quality Evaluator]
    Evaluator -->|Log & Escalate| DB[(SQLite Persistent Audit DB)]
    DB -->|Continuous Retraining| Classifier
    DB --> Dashboard[Streamlit Enterprise Dashboard & Grafana]
```

---

## 🚀 Key Enterprise Features

1. **12-Signal Intelligent Router**: Combines prompt length, task category, estimated reasoning complexity, required context tokens, structured JSON requirement, tool calling, vision, streaming, latency sensitivity, cost budget, model load, and fallback chains.
2. **Open-Source Model Registry**: Manages `gemma3:4b`, `llama3.2`, `phi3:mini`, and `qwen2.5:7b-instruct` with configurable enterprise cost metadata, token throughput, and availability scoring.
3. **Scikit-Learn Task Classifier**: Classifies prompts across **14 enterprise categories**: `grammar`, `translation`, `extraction`, `classification`, `summarization`, `coding`, `reasoning`, `creative_writing`, `legal`, `financial`, `mathematical`, `conversational`, `rag`, and `sql`.
4. **Declarative YAML Policy Engine (`routing_policy.yaml`)**: Define rules, cost budgets, and capability requirements per task type without editing code.
5. **Zero-Cost Quality Verification & Automatic Escalation**: Uses reference-model scoring (`qwen2.5:7b-instruct`), rule-based JSON validators, ROUGE-L, and semantic similarity embeddings (`BAAI/bge-small-en-v1.5`) to verify responses. If quality drops below threshold, the system automatically escalates.
6. **A/B Testing & Canary Rollouts**: Split traffic to test new models or policy variations in production.
7. **Full Observability Suite**: Persistent SQLite audit logging, Prometheus metrics export (`/metrics`), automated benchmark runner, Locust load-testing suite, and an interactive Streamlit dashboard.

---

## 📊 Benchmark Comparison Table

| Model | Provider | Quality Tier | Avg Latency (ms) | Avg Speed (tokens/s) | Supports JSON | Est. Input ($/1M) | Est. Output ($/1M) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemma 3 4B** | Ollama | Tier 1 | 150 ms | 65.0 | Yes | $0.05 | $0.10 |
| **Llama 3.2 3B** | Ollama | Tier 2 | 220 ms | 55.0 | Yes | $0.10 | $0.20 |
| **Phi-3 Mini 3.8B** | Ollama | Tier 2 | 200 ms | 58.0 | Yes | $0.08 | $0.15 |
| **Qwen 2.5 7B** | Ollama | Tier 3 | 450 ms | 38.0 | Yes | $0.25 | $0.50 |
| *GPT-4o (Baseline)* | *Proprietary* | *Reference* | *800 ms* | *40.0* | *Yes* | *$2.50* | *$10.00* |

---

## 🔌 REST API Documentation

### `POST /v1/completions`
Main completion endpoint with automatic model routing and cost savings computation.
```json
{
  "prompt": "Correct this grammar: He don't like running.",
  "max_tokens": 200,
  "temperature": 0.3,
  "json_mode": false,
  "allow_escalation": true
}
```
#### Sample Response:
```json
{
  "request_id": "c7a8b9e0",
  "response_text": "Here is the grammatically corrected text:\n\n\"He doesn't like running.\"",
  "selected_model": "gemma3:4b",
  "routing_reason": "Task 'grammar' (confidence 0.94) with Simple complexity. Selected gemma3:4b (Tier 1, ~150.0ms) for $0.000030, saving $0.002170 (98.6%) vs GPT-4o baseline.",
  "task_category": "grammar",
  "complexity_level": "Simple",
  "latency_ms": 115.4,
  "quality_score": 0.92,
  "was_escalated": false,
  "estimated_cost_usd": 0.00003,
  "baseline_cost_usd": 0.0022,
  "estimated_savings_usd": 0.00217,
  "savings_percentage": 98.6
}
```

### Other Endpoints
- `GET /v1/models`: List all registered models and capabilities.
- `GET /v1/stats`: Aggregate KPIs (total requests, total cost saved, escalation rate).
- `GET /v1/providers`: Provider health and circuit breaker states.
- `GET /v1/router`: Inspect active routing policies.
- `PUT /v1/router`: Dynamically update routing policy parameters.
- `GET /v1/analytics`: Chart data for dashboard visualizations.
- `GET /v1/benchmarks`: Retrieve automated benchmark run results.
- `POST /v1/replay`: Replay a historical request through current routing policies.

---

## 🛠️ Setup & Running Locally

### 1. Requirements
- Python 3.11+
- [Ollama](https://ollama.ai) (Optional; if offline, the autopilot automatically switches to high-fidelity simulation mode!)

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run FastAPI Backend Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Run Enterprise Streamlit Dashboard
```bash
streamlit run app/dashboard/streamlit_app.py --server.port 8501
```
Open `http://localhost:8501` in your browser to test interactive routing and view live ROI charts!

### 5. Run Automated Benchmark Suite & Load Tests
```bash
# Run benchmark runner
python benchmarks/benchmark_runner.py

# Run Locust concurrent enterprise load tests
locust -f benchmarks/locustfile.py --host=http://localhost:8000
```

### 6. Run with Docker Compose
```bash
docker-compose up --build -d
```
Starts:
- **FastAPI Gateway**: `http://localhost:8000`
- **Streamlit Enterprise Dashboard**: `http://localhost:8501`
- **Prometheus**: `http://localhost:9090`
- **Grafana**: `http://localhost:3000`

---

## 🎤 Interview & Portfolio Discussion Points

- **Why use Declarative Policy Files instead of Hardcoded `if/else`?**
  Declarative YAML policies allow AI platform teams to tune complexity thresholds, fallback chains, and budget constraints on the fly without deploying code changes.
- **How does Zero-Cost Evaluation work without GPT-4o?**
  By leveraging `Qwen 2.5 7B Instruct` as an open-source reference evaluator combined with sentence embeddings (`BAAI/bge-small-en-v1.5`), schema validators, and ROUGE-L metrics, evaluation remains 100% free while maintaining rigor.
- **How does the Circuit Breaker prevent cascading failures?**
  If a local model or provider times out or trips the failure threshold, the `CircuitBreaker` transitions from `CLOSED` to `OPEN`, immediately fast-failing over to the next model in the fallback chain without dropping user traffic.
- **How does the Feedback Loop continuously improve routing?**
  All requests and user feedback scores are stored in SQLite. The Scikit-learn classifier (`SGDClassifier` with TF-IDF n-grams) supports `.retrain()`, allowing the router to adapt to organizational prompt patterns over time.
