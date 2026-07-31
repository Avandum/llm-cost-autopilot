"""
Enterprise Console Dashboard for LLM Cost Autopilot.

A sleek, professional, executive-grade dashboard for real-time model routing,
cost savings analysis, provider health monitoring, and declarative policy inspection.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import json
import os
import sys
from pathlib import Path

# Add project root to path so internal modules can be imported directly
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.classifier.request_analyzer import request_analyzer
from app.router.ab_router import ab_router
from app.providers.provider_manager import provider_manager
from app.evaluation.evaluator import quality_evaluator
from app.evaluation.escalation import escalation_manager
from app.analytics.db import db_manager
from app.analytics.analytics_service import analytics_service
from app.registry.model_registry import registry
from app.router.policy_engine import policy_engine
from app.config.settings import settings

st.set_page_config(
    page_title="LLM Cost Autopilot | Enterprise Console",
    page_icon="·",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sleek, executive dark mode styling with Inter/Roboto typography and crisp cards
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #E2E8F0;
    }
    
    .stApp {
        background-color: #0B0E14;
    }

    /* Top header styling */
    .console-header {
        border-bottom: 1px solid #1E2330;
        padding-bottom: 1.2rem;
        margin-bottom: 1.5rem;
    }
    .console-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #F8FAFC;
        margin: 0 0 0.4rem 0;
    }
    .console-subtitle {
        font-size: 0.925rem;
        color: #94A3B8;
        margin: 0;
        line-height: 1.5;
    }

    /* Metric card styling */
    .kpi-container {
        display: flex;
        flex-direction: column;
        background-color: #111621;
        border: 1px solid #1E2535;
        border-radius: 8px;
        padding: 18px 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
        transition: border-color 0.15s ease;
        height: 100%;
    }
    .kpi-container:hover {
        border-color: #2D3748;
    }
    .kpi-label {
        font-size: 0.775rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8A99AD;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 4px;
    }
    .kpi-subtext {
        font-size: 0.8rem;
        font-weight: 500;
        color: #38BDF8;
    }
    .kpi-subtext-green {
        font-size: 0.8rem;
        font-weight: 500;
        color: #34D399;
    }
    
    /* Section containers */
    .panel-box {
        background-color: #111621;
        border: 1px solid #1E2535;
        border-radius: 8px;
        padding: 20px;
        margin-top: 16px;
        margin-bottom: 16px;
    }
    .panel-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #E2E8F0;
        margin-bottom: 10px;
    }
    .panel-text {
        font-size: 0.875rem;
        color: #CBD5E1;
        line-height: 1.6;
    }

    /* Custom table styling override */
    .dataframe {
        font-size: 0.85rem !important;
    }

    /* Custom Streamlit Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        border-bottom: 1px solid #1E2535;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        font-size: 0.9rem;
        font-weight: 500;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        color: #38BDF8 !important;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Executive Console Header
st.markdown("""
<div class="console-header">
    <div class="console-title">LLM Cost Autopilot | Enterprise Routing Console</div>
    <div class="console-subtitle">
        Automated model selection, zero-cost quality verification, and real-time cost optimization across open-source language models.
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "Live Autopilot Console",
    "Enterprise Analytics & ROI",
    "Provider Health & Circuit Breakers",
    "Model Registry & Policies",
])

# ---------------------------------------------------------
# TAB 1: LIVE AUTOPILOT CONSOLE
# ---------------------------------------------------------
with tab1:
    col_main, col_sidebar = st.columns([7, 3])

    with col_sidebar:
        st.markdown("#### Routing Parameters")
        cost_budget = st.slider("Max Acceptable Cost ($ / request)", 0.0, 0.05, 0.01, step=0.001)
        max_latency = st.slider("Max Acceptable Latency (ms)", 100, 5000, 2000, step=100)
        allow_esc = st.checkbox("Enable Automatic Quality Escalation", value=True)
        json_mode_cb = st.checkbox("Enforce Structured JSON Output", value=False)
        canary_pct = st.slider("A/B Canary Traffic Split (%)", 0, 100, 0, step=5)
        canary_model = st.selectbox("Canary Target Model", [m.name for m in registry.list_models()], index=0)

        st.markdown("---")
        st.markdown("#### Standard Test Benchmarks")
        preset = st.radio("Select preset prompt:", [
            "Custom Input",
            "Grammar: Correct this grammar: He don't go to school yesterday.",
            "Translation: Translate this sentence to Urdu: This system reduces costs automatically.",
            "Summarization: Summarize the key trade-offs between monolithic and microservice architectures.",
            "Coding: Write a Python async decorator that retries 3 times with exponential backoff.",
            "Legal: Analyze this legal contract clause and identify contradictory liability terms.",
            "SQL: Write a complex SQL query using CTEs and window functions to rank sales reps.",
        ], label_visibility="collapsed")

    with col_main:
        default_prompt = ""
        if preset != "Custom Input":
            default_prompt = preset.split(": ", 1)[1] if ": " in preset else preset

        user_prompt = st.text_area(
            "Input Prompt",
            value=default_prompt,
            height=180,
            placeholder="Enter prompt text to execute intelligent routing and inference...",
        )

        execute_btn = st.button("Execute Autopilot Routing", type="primary", use_container_width=True)

        if execute_btn and user_prompt.strip():
            with st.spinner("Analyzing signals, evaluating declarative policies, and executing completion..."):
                import asyncio
                analyzed = request_analyzer.analyze(
                    prompt=user_prompt,
                    require_json=json_mode_cb,
                    max_latency_ms=float(max_latency),
                    cost_budget_usd=float(cost_budget),
                )
                decision = ab_router.route(
                    request=analyzed,
                    canary_traffic_percentage=float(canary_pct),
                    canary_model_name=canary_model if canary_pct > 0 else None,
                )

                try:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    completion_res = loop.run_until_complete(
                        provider_manager.execute_completion(
                            model_name=decision.selected_model,
                            prompt=user_prompt,
                            json_mode=json_mode_cb,
                            fallback_chain=decision.fallback_chain,
                        )
                    )
                except Exception as e:
                    st.error(f"Inference error across fallback chain: {e}")
                    st.stop()

                eval_res = quality_evaluator.evaluate(
                    output_text=completion_res.text,
                    task_category=analyzed.task_category,
                    requires_json=analyzed.requires_json,
                )
                q_score = eval_res["quality_score"]

                final_res, was_esc, esc_reason = loop.run_until_complete(
                    escalation_manager.evaluate_and_escalate(
                        prompt=user_prompt,
                        initial_response=completion_res,
                        quality_score=q_score,
                        quality_threshold=decision.quality_threshold,
                        allow_escalation=allow_esc and decision.allow_escalation,
                        json_mode=json_mode_cb,
                    )
                )
                loop.close()

                # Cost calculation
                spec = registry.get_model(final_res.model)
                est_cost = spec.estimate_cost(final_res.input_tokens, final_res.output_tokens) if spec else decision.estimated_cost_usd
                saved_usd = max(0.0, decision.baseline_cost_usd - est_cost)
                saved_pct = (saved_usd / decision.baseline_cost_usd * 100.0) if decision.baseline_cost_usd > 0 else 0.0

                # Log request to SQLite
                import uuid
                req_id = str(uuid.uuid4())[:8]
                db_manager.log_request(
                    request_id=req_id,
                    prompt=user_prompt,
                    task_category=analyzed.task_category,
                    complexity_level=analyzed.complexity_level,
                    chosen_model=final_res.model,
                    latency_ms=final_res.latency_ms,
                    input_tokens=final_res.input_tokens,
                    output_tokens=final_res.output_tokens,
                    quality_score=q_score,
                    was_escalated=was_esc,
                    escalation_reason=esc_reason,
                    estimated_cost_usd=round(est_cost, 6),
                    baseline_cost_usd=round(decision.baseline_cost_usd, 6),
                    cost_saved_usd=round(saved_usd, 6),
                )

            # Executive KPI Cards
            st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)
            kpi_cols = st.columns(6)

            with kpi_cols[0]:
                st.markdown(f"""
                <div class="kpi-container">
                    <div class="kpi-label">Selected Model</div>
                    <div class="kpi-value" style="font-size: 1.25rem;">{final_res.model}</div>
                    <div class="kpi-subtext">Tier {spec.quality_tier if spec else '1'}</div>
                </div>
                """, unsafe_allow_html=True)

            with kpi_cols[1]:
                st.markdown(f"""
                <div class="kpi-container">
                    <div class="kpi-label">Task Category</div>
                    <div class="kpi-value" style="font-size: 1.25rem;">{analyzed.task_category.upper()}</div>
                    <div class="kpi-subtext">{analyzed.complexity_level} Complexity</div>
                </div>
                """, unsafe_allow_html=True)

            with kpi_cols[2]:
                st.markdown(f"""
                <div class="kpi-container">
                    <div class="kpi-label">Estimated Cost</div>
                    <div class="kpi-value">${est_cost:.6f}</div>
                    <div class="kpi-subtext">vs ${decision.baseline_cost_usd:.4f} base</div>
                </div>
                """, unsafe_allow_html=True)

            with kpi_cols[3]:
                st.markdown(f"""
                <div class="kpi-container">
                    <div class="kpi-label">Cost Savings</div>
                    <div class="kpi-value">${saved_usd:.6f}</div>
                    <div class="kpi-subtext-green">+{saved_pct:.1f}% vs GPT-4o</div>
                </div>
                """, unsafe_allow_html=True)

            with kpi_cols[4]:
                st.markdown(f"""
                <div class="kpi-container">
                    <div class="kpi-label">Quality Score</div>
                    <div class="kpi-value">{q_score:.2f}</div>
                    <div class="kpi-subtext">Threshold: {decision.quality_threshold:.2f}</div>
                </div>
                """, unsafe_allow_html=True)

            with kpi_cols[5]:
                st.markdown(f"""
                <div class="kpi-container">
                    <div class="kpi-label">Latency</div>
                    <div class="kpi-value">{final_res.latency_ms:.1f} ms</div>
                    <div class="kpi-subtext">Budget: {max_latency} ms</div>
                </div>
                """, unsafe_allow_html=True)

            # Routing Decision Panel
            st.markdown(f"""
            <div class="panel-box">
                <div class="panel-title">Routing Decision Rationale</div>
                <div class="panel-text">
                    {decision.routing_reason}
                    {"<br><span style='color: #F59E0B;'><strong>Escalation Triggered:</strong> " + esc_reason + "</span>" if was_esc else ""}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Model Completion Output
            st.markdown("#### Model Response")
            st.code(final_res.text, language="json" if json_mode_cb else "markdown")

# ---------------------------------------------------------
# TAB 2: ENTERPRISE ANALYTICS & ROI
# ---------------------------------------------------------
with tab2:
    stats = analytics_service.get_summary_stats()

    kpi_cols2 = st.columns(5)
    with kpi_cols2[0]:
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-label">Total Processed Requests</div>
            <div class="kpi-value">{stats['total_requests']:,}</div>
            <div class="kpi-subtext">Audit Logs Recorded</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_cols2[1]:
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-label">Total Cost Savings</div>
            <div class="kpi-value">${stats['total_saved_usd']:.4f}</div>
            <div class="kpi-subtext-green">{stats['savings_percentage']:.1f}% Savings Ratio</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_cols2[2]:
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-label">Actual Model Spend</div>
            <div class="kpi-value">${stats['total_cost_usd']:.4f}</div>
            <div class="kpi-subtext">vs ${stats['total_baseline_usd']:.4f} Base</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_cols2[3]:
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-label">Average Latency</div>
            <div class="kpi-value">{stats['avg_latency_ms']:.1f} ms</div>
            <div class="kpi-subtext">Across All Tiers</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi_cols2[4]:
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-label">Average Quality Score</div>
            <div class="kpi-value">{stats['avg_quality_score']:.2f}</div>
            <div class="kpi-subtext">Escalation Rate: {stats['escalation_rate_pct']:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Model Selection Distribution")
        model_dist = analytics_service.get_model_usage_distribution()
        if model_dist:
            df_models = pd.DataFrame(list(model_dist.items()), columns=["Model", "Requests"])
            fig_pie = px.pie(
                df_models,
                names="Model",
                values="Requests",
                hole=0.5,
                template="plotly_dark",
                color_discrete_sequence=["#38BDF8", "#34D399", "#818CF8", "#F59E0B"]
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No requests logged yet. Execute a test prompt in the Live Autopilot Console.")

    with chart_col2:
        st.markdown("#### Task Category Distribution")
        task_dist = analytics_service.get_task_type_distribution()
        if task_dist:
            df_tasks = pd.DataFrame(list(task_dist.items()), columns=["Task Category", "Requests"])
            fig_bar = px.bar(
                df_tasks,
                x="Task Category",
                y="Requests",
                template="plotly_dark",
                color_discrete_sequence=["#38BDF8"]
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No requests logged yet.")

    st.markdown("#### Recent Audit Log")
    recent = analytics_service.get_recent_requests(limit=20)
    if recent:
        df_recent = pd.DataFrame(recent)
        display_cols = ["request_id", "task_category", "complexity_level", "chosen_model", "latency_ms", "quality_score", "cost_saved_usd", "timestamp"]
        available_cols = [c for c in display_cols if c in df_recent.columns]
        st.dataframe(df_recent[available_cols], use_container_width=True)
    else:
        st.info("No audit entries available.")

# ---------------------------------------------------------
# TAB 3: PROVIDER HEALTH & CIRCUIT BREAKERS
# ---------------------------------------------------------
with tab3:
    st.markdown("#### Registered Model Provider Status")
    import asyncio
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    health_reports = loop.run_until_complete(provider_manager.get_provider_health_reports())
    loop.close()

    df_health = pd.DataFrame([r.model_dump() for r in health_reports])
    st.dataframe(df_health, use_container_width=True)

# ---------------------------------------------------------
# TAB 4: MODEL REGISTRY & POLICIES
# ---------------------------------------------------------
with tab4:
    st.markdown("#### Registered Open-Source Models")
    df_reg = pd.DataFrame([m.model_dump() for m in registry.list_models()])
    st.dataframe(
        df_reg[["name", "display_name", "quality_tier", "average_latency_ms", "input_cost_per_m_tokens", "output_cost_per_m_tokens", "supports_json", "supports_tool_calling"]],
        use_container_width=True
    )

    st.markdown("---")
    st.markdown("#### Declarative Routing Policies by Task Category")
    for task_name, p_rule in policy_engine.task_policies.items():
        with st.expander(f"Task Category: {task_name.upper()} — {p_rule.description}"):
            st.json(p_rule.model_dump())
