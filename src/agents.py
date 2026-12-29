"""Task 3: Multi-Agent Retail Intelligence AI System.

Architecture (5 Specialized Agents):
1. Manager Agent     - Routes intent, coordinates specialists, synthesizes final response
2. Data Analyst      - Executes verified Pandas analytics on orders/revenue/returns/defects + Plotly chart specs
3. Classifier Agent  - Classifies custom reviews or summarizes classified review distributions & severity
4. Knowledge Agent   - Queries ChromaDB RAG engine for grounded policy citations & SLAs
5. Recommender Agent - Converts analytics + defects + policy rules into prioritized P0/P1/P2 action plans

Works seamlessly in TWO modes:
- Live Groq LLM mode (when GROQ_API_KEY is supplied)
- Local Analytical Mode (deterministic multi-agent execution using real Pandas + ChromaDB RAG)
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.classifier import (
    CATEGORIES,
    CATEGORY_METADATA,
    classify_review_rule_based,
    classify_review_with_groq,
    get_classification_summary,
    get_top_review_phrases,
)
from src.data_pipeline import (
    CleaningReport,
    build_analyst_context,
    defect_rates_by_category,
    defect_rates_by_product,
    discount_impact,
    format_pkr,
    get_kpis,
    issue_breakdown_by_city,
    monthly_trend,
    revenue_by_category,
    revenue_by_channel,
    revenue_by_city,
    revenue_by_product,
)
from src.rag_engine import RetailRAGEngine


@dataclass
class AgentTraceStep:
    """Structured execution trace entry for one agent invocation."""

    agent_name: str
    role: str
    icon: str
    status: str
    latency_ms: int
    summary: str
    tools_used: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "role": self.role,
            "icon": self.icon,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "summary": self.summary,
            "tools_used": self.tools_used,
            "details": self.details,
        }


@dataclass
class MultiAgentResult:
    """Full output returned by the Manager Agent orchestrator."""

    query: str
    final_answer: str
    agents_invoked: list[str]
    trace: list[AgentTraceStep]
    citations: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    chart_specs: list[dict[str, Any]]
    mode: str
    total_latency_ms: int


DEMO_SCENARIOS: list[dict[str, str]] = [
    {
        "label": "Highest Defect Product + Warranty Action",
        "icon": "🔧",
        "prompt": "Which product has the highest defect rate, how much revenue is at risk, and what warranty & return policy action should we take?",
    },
    {
        "label": "Karachi vs Lahore Performance & Delivery",
        "icon": "🏙️",
        "prompt": "Compare Karachi and Lahore net revenue after discount, return rates, and delivery issues. What are the delivery SLAs for both cities?",
    },
    {
        "label": "Classify Live Customer Complaint",
        "icon": "📝",
        "prompt": "Classify this review and tell me the exact policy & action: 'My earbuds stopped working after 3 days, the box was missing an accessory, and my refund is still pending.'",
    },
    {
        "label": "Executive Action Plan (Reduce Returns)",
        "icon": "🎯",
        "prompt": "Give me a prioritized P0/P1/P2 business recommendation plan to reduce returns, product defects, and delivery complaints over the next 90 days.",
    },
    {
        "label": "Billing & Duplicate Charge Investigation",
        "icon": "💳",
        "prompt": "How many billing issues and duplicate charges appeared in reviews, and what is our official refund and billing policy?",
    },
]


class RetailMultiAgentSystem:
    """Coordinator encapsulating the 5 specialized retail intelligence agents."""

    KNOWN_CITIES = ["Karachi", "Lahore", "Islamabad", "Multan", "Peshawar"]
    KNOWN_CATEGORIES = ["Cooling", "Kitchen", "Audio", "Office"]

    def __init__(
        self,
        orders_df: pd.DataFrame,
        products_df: pd.DataFrame,
        classified_reviews_df: pd.DataFrame,
        rag_engine: RetailRAGEngine,
        cleaning_report: CleaningReport | None = None,
    ) -> None:
        self.orders_df = orders_df
        self.products_df = products_df
        self.classified_reviews_df = classified_reviews_df
        self.rag_engine = rag_engine
        self.cleaning_report = cleaning_report

    # ------------------------------------------------------------------
    # Intent & entity extraction helpers
    # ------------------------------------------------------------------
    def _extract_entities(self, query: str) -> dict[str, list[str]]:
        ql = query.lower()
        cities = [c for c in self.KNOWN_CITIES if c.lower() in ql]
        categories = [c for c in self.KNOWN_CATEGORIES if c.lower() in ql]
        product_names = sorted(self.products_df["product_name"].unique().tolist())
        products = [p for p in product_names if re.search(rf"\b{re.escape(p.lower())}\b", ql)]
        channels = [ch for ch in ["Online", "Store"] if re.search(rf"\b{ch.lower()}\b", ql)]
        return {
            "cities": cities,
            "categories": categories,
            "products": products,
            "channels": channels,
        }

    def _extract_quoted_review(self, query: str) -> str | None:
        # Look for single or double quoted text longer than 15 chars
        double_m = re.findall(r'"([^"]{15,})"', query)
        if double_m:
            return double_m[0].strip()
        single_m = re.findall(r"'([^']{15,})'", query)
        if single_m:
            return single_m[0].strip()
        if ":" in query and any(w in query.lower() for w in ["classify", "categorize", "triage", "review"]):
            after = query.split(":", 1)[1].strip()
            if len(after) >= 12:
                return after
        return None

    def _route_with_manager(
        self, query: str, api_key: str | None, model: str
    ) -> tuple[list[str], str, AgentTraceStep]:
        t0 = time.perf_counter()
        ql = query.lower()

        # Heuristic smart baseline (guaranteed sensible routing)
        selected: set[str] = set()
        if any(k in ql for k in ["revenue", "sales", "order", "city", "compare", "trend", "month", "discount", "return", "cancel", "channel", "store", "online", "product", "top", "highest", "lowest", "risk", "aov", "unit", "karachi", "lahore", "islamabad", "multan", "peshawar"]):
            selected.add("data_analyst")
        if any(k in ql for k in ["review", "classify", "categorize", "defect", "complaint", "sentiment", "feedback", "billing", "duplicate", "missing", "broken", "overheat", "triage"]):
            selected.add("classifier")
        if any(k in ql for k in ["policy", "warranty", "refund", "sla", "rule", "return", "delivery", "earbud", "48 hour", "14 day", "7 day", "seven day", "accidental", "action", "duplicate charge"]):
            selected.add("knowledge")
        if any(k in ql for k in ["recommend", "plan", "action", "reduce", "improve", "strategy", "fix", "next step", "priority", "90 day", "roadmap", "should we"]):
            selected.add("recommender")
            selected.update(["data_analyst", "classifier", "knowledge"])

        if not selected:
            selected = {"data_analyst", "classifier", "knowledge"}

        routing_note = "Keyword & intent router"
        if api_key:
            try:
                from groq import Groq

                client = Groq(api_key=api_key)
                resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are the Manager Agent for a Retail Intelligence Multi-Agent System. "
                                "Select which specialist agents are needed from: "
                                '["data_analyst", "classifier", "knowledge", "recommender"]. '
                                'Return ONLY JSON: {"agents": [...], "reason": "short 1-sentence reason"}.'
                            ),
                        },
                        {"role": "user", "content": query},
                    ],
                    temperature=0.0,
                    max_tokens=150,
                    response_format={"type": "json_object"},
                )
                parsed = json.loads(resp.choices[0].message.content or "{}")
                valid = {"data_analyst", "classifier", "knowledge", "recommender"}
                llm_agents = [a for a in parsed.get("agents", []) if a in valid]
                if llm_agents:
                    # Preserve critical specialists if recommender is requested
                    selected = set(llm_agents) | ({"data_analyst", "knowledge"} if "recommender" in llm_agents else set())
                    routing_note = f"Groq LLM router ({parsed.get('reason', 'intent matched')})"
            except Exception:
                routing_note = "Heuristic router (LLM routing fallback)"

        ordered = [a for a in ["data_analyst", "classifier", "knowledge", "recommender"] if a in selected]
        latency = int((time.perf_counter() - t0) * 1000)
        trace = AgentTraceStep(
            agent_name="Manager Agent",
            role="Orchestrator & Router",
            icon="🧠",
            status="completed",
            latency_ms=latency,
            summary=f"Routed query to {', '.join(a.replace('_', ' ').title() for a in ordered)}.",
            tools_used=["Intent Classifier", "Workflow Planner"],
            details={"selected_agents": ordered, "routing_mode": routing_note},
        )
        return ordered, routing_note, trace

    # ------------------------------------------------------------------
    # Specialist 1: Data Analyst Agent
    # ------------------------------------------------------------------
    def _run_data_analyst(self, query: str) -> tuple[str, list[dict[str, Any]], AgentTraceStep]:
        t0 = time.perf_counter()
        entities = self._extract_entities(query)
        ql = query.lower()

        filtered = self.orders_df.copy()
        scope_parts = []
        if entities["cities"]:
            filtered = filtered[filtered["city"].isin(entities["cities"])]
            scope_parts.append(f"Cities: {', '.join(entities['cities'])}")
        if entities["categories"]:
            filtered = filtered[filtered["category"].isin(entities["categories"])]
            scope_parts.append(f"Categories: {', '.join(entities['categories'])}")
        if entities["products"]:
            filtered = filtered[filtered["product_name"].isin(entities["products"])]
            scope_parts.append(f"Products: {', '.join(entities['products'])}")
        if entities["channels"]:
            filtered = filtered[filtered["channel"].isin(entities["channels"])]
            scope_parts.append(f"Channels: {', '.join(entities['channels'])}")

        if filtered.empty:
            filtered = self.orders_df.copy()
            scope_label = "All Data (fallback: no exact entity match)"
        else:
            scope_label = " | ".join(scope_parts) if scope_parts else "Full Dataset (5,000 Clean Orders)"

        kpis = get_kpis(filtered, self.classified_reviews_df)
        by_city = revenue_by_city(filtered)
        by_prod = revenue_by_product(filtered)
        by_cat = revenue_by_category(filtered)
        by_chan = revenue_by_channel(filtered)
        monthly = monthly_trend(filtered)
        prod_defects = defect_rates_by_product(filtered, self.classified_reviews_df)
        city_issues = issue_breakdown_by_city(filtered, self.classified_reviews_df)

        charts: list[dict[str, Any]] = []
        tools_used = ["Pandas Aggregation Engine", "Revenue & Discount Calculator"]

        bullets = [
            f"**Scope**: {scope_label}",
            f"**Orders**: {kpis['total_orders']:,} clean orders ({kpis['total_units']:,} units) | "
            f"Completed: {kpis['completion_rate_pct']:.1f}%, Returned: {kpis['return_rate_pct']:.1f}%, Cancelled: {kpis['cancellation_rate_pct']:.1f}%",
            f"**Net Revenue (after discount)**: {format_pkr(kpis['net_revenue_pkr'])} "
            f"(Gross: {format_pkr(kpis['gross_revenue_pkr'])}, Discounts: {format_pkr(kpis['discount_amount_pkr'])}, Avg Disc: {kpis['avg_discount_pct']:.1f}%)",
            f"**Realized Revenue (Completed only)**: {format_pkr(kpis['realized_revenue_pkr'])} | AOV: {format_pkr(kpis['avg_order_value_pkr'])}",
        ]

        # Decide the most informative inline chart(s) for this query
        if "defect" in ql and not prod_defects.empty:
            top_d = prod_defects.head(5)
            bullets.append(
                "**Top Defect Products (by % of reviews)**: "
                + "; ".join(
                    f"{r['product_name']} ({r['defect_rate_of_reviews_pct']:.1f}%, {int(r['Product Defect'])}/{int(r['total_reviews'])} reviews, return {r['return_rate_pct']:.1f}%)"
                    for _, r in top_d.iterrows()
                )
            )
            charts.append(
                {
                    "type": "bar",
                    "title": "Product Defect Rate (% of Reviews) vs Return Rate",
                    "data": prod_defects.head(10).to_dict(orient="records"),
                    "x": "product_name",
                    "y": "defect_rate_of_reviews_pct",
                    "color": "category",
                    "y_label": "Defect Rate (%)",
                }
            )
            tools_used.append("Defect Rate Analyzer")
        elif len(entities["cities"]) >= 2 or "city" in ql or "compare" in ql:
            bullets.append(
                "**City Breakdown**: "
                + "; ".join(
                    f"{r['city']}: {format_pkr(r['net_revenue_pkr'])} ({int(r['orders'])} orders, return {r['return_rate_pct']:.1f}%)"
                    for _, r in by_city.iterrows()
                )
            )
            charts.append(
                {
                    "type": "bar",
                    "title": "Net Revenue After Discount by City (PKR)",
                    "data": by_city.to_dict(orient="records"),
                    "x": "city",
                    "y": "net_revenue_pkr",
                    "color": "city",
                    "y_label": "Net Revenue (PKR)",
                }
            )
            if not city_issues.empty:
                tools_used.append("City Issue Comparator")
                bullets.append(
                    "**City Delivery & Defect Issues**: "
                    + "; ".join(
                        f"{r['city']}: {int(r['Delivery Issue'])} delivery ({r['delivery_issue_rate_pct']:.1f}% of reviews), "
                        f"{int(r['Product Defect'])} defects"
                        for _, r in city_issues.iterrows()
                    )
                )
        elif "month" in ql or "trend" in ql:
            charts.append(
                {
                    "type": "line",
                    "title": "Monthly Net Revenue Trend (PKR)",
                    "data": monthly.to_dict(orient="records"),
                    "x": "order_month_label",
                    "y": "net_revenue_pkr",
                    "y_label": "Net Revenue (PKR)",
                }
            )
        elif "discount" in ql:
            disc_df = discount_impact(filtered)
            charts.append(
                {
                    "type": "bar",
                    "title": "Net Revenue by Discount Tier",
                    "data": disc_df.to_dict(orient="records"),
                    "x": "discount_pct",
                    "y": "net_revenue_pkr",
                    "y_label": "Net Revenue (PKR)",
                }
            )
        else:
            top_p = by_prod.head(5)
            bullets.append(
                "**Top Products by Net Revenue**: "
                + "; ".join(
                    f"{r['product_name']}: {format_pkr(r['net_revenue_pkr'])}"
                    for _, r in top_p.iterrows()
                )
            )
            charts.append(
                {
                    "type": "bar",
                    "title": "Top Products by Net Revenue After Discount (PKR)",
                    "data": by_prod.head(10).to_dict(orient="records"),
                    "x": "product_name",
                    "y": "net_revenue_pkr",
                    "color": "category",
                    "y_label": "Net Revenue (PKR)",
                }
            )

        # Include full compact context for downstream LLM synthesis
        structured_context = build_analyst_context(
            filtered, self.classified_reviews_df, self.cleaning_report
        )
        latency = int((time.perf_counter() - t0) * 1000)
        trace = AgentTraceStep(
            agent_name="Data Analyst Agent",
            role="Quantitative Retail Analytics",
            icon="📊",
            status="completed",
            latency_ms=latency,
            summary=f"Analyzed {kpis['total_orders']:,} orders ({format_pkr(kpis['net_revenue_pkr'], compact=True)} net rev) & {len(charts)} chart(s).",
            tools_used=tools_used,
            details={"scope": scope_label, "kpis": kpis},
        )
        report = "\n".join(bullets) + "\n\n" + structured_context
        return report, charts, trace

    # ------------------------------------------------------------------
    # Specialist 2: Classifier Agent
    # ------------------------------------------------------------------
    def _run_classifier(
        self, query: str, api_key: str | None, model: str
    ) -> tuple[str, dict[str, Any], AgentTraceStep]:
        t0 = time.perf_counter()
        quoted_review = self._extract_quoted_review(query)
        tools_used = ["5-Category Review Classifier"]
        payload: dict[str, Any] = {}

        if quoted_review:
            if api_key:
                res = classify_review_with_groq(quoted_review, api_key=api_key, model=model)
                tools_used.append("Groq LLM Structured Classifier")
            else:
                res = classify_review_rule_based(quoted_review)
            sec = res.get("secondary_categories", [])
            payload = {"live_review": quoted_review, "classification": res}
            lines = [
                f"**Live Review Analyzed**: *\"{quoted_review}\"*",
                f"- **Primary Category**: {res['icon']} **{res['issue_category']}** (confidence: {res['confidence']:.0%})",
                f"- **Sentiment / Severity**: {res['sentiment']} / **{res['severity']}**",
                f"- **Mapped Policy**: `{res['policy_source']}`",
                f"- **Recommended SLA Action**: {res['sla_action']}",
            ]
            if sec:
                lines.append(f"- **Secondary Issue(s) Detected**: {', '.join(sec)}")
            summary_line = f"Classified live review as '{res['issue_category']}' ({res['confidence']:.0%})."
            if sec:
                summary_line += f" Also flagged: {', '.join(sec)}."
        else:
            tools_used.append("Classified Reviews Dataset (1,200 rows)")
            summary_df = get_classification_summary(self.classified_reviews_df)
            entities = self._extract_entities(query)
            rev_slice = self.classified_reviews_df.copy()
            if entities["cities"] and "city" in rev_slice.columns:
                rev_slice = rev_slice[rev_slice["city"].isin(entities["cities"])]
            if entities["products"] and "product_name" in rev_slice.columns:
                rev_slice = rev_slice[rev_slice["product_name"].isin(entities["products"])]
            if rev_slice.empty:
                rev_slice = self.classified_reviews_df

            summary_df = get_classification_summary(rev_slice)
            lines = [f"**Classified Reviews Distribution ({len(rev_slice):,} reviews)**:"]
            for _, r in summary_df.iterrows():
                lines.append(
                    f"- **{r['issue_category']}**: {int(r['count'])} reviews ({r['share_pct']:.1f}%) — "
                    f"Severity: {r['severity']} | Policy: `{r['policy_source']}`"
                )

            ql = query.lower()
            focus_cat = None
            if "billing" in ql or "duplicate" in ql or "refund" in ql:
                focus_cat = "Billing Issue"
            elif "defect" in ql or "broken" in ql or "overheat" in ql:
                focus_cat = "Product Defect"
            elif "delivery" in ql or "courier" in ql or "late" in ql:
                focus_cat = "Delivery Issue"
            elif "missing" in ql or "wrong product" in ql or "fulfillment" in ql:
                focus_cat = "Fulfillment Issue"

            if focus_cat:
                phrases = get_top_review_phrases(rev_slice, category=focus_cat, top_n=5)
                lines.append(f"\n**Top `{focus_cat}` Complaints**:")
                for _, p in phrases.iterrows():
                    lines.append(f"- \"{p['review_text']}\" — {int(p['count'])} cases ({p['share_pct']:.1f}% of {focus_cat})")

            payload = {"summary": summary_df.to_dict(orient="records"), "focus_category": focus_cat}
            summary_line = f"Summarized {len(rev_slice):,} reviews across 5 categories."

        latency = int((time.perf_counter() - t0) * 1000)
        trace = AgentTraceStep(
            agent_name="Classifier Agent",
            role="Review Triage & Severity",
            icon="🏷️",
            status="completed",
            latency_ms=latency,
            summary=summary_line,
            tools_used=tools_used,
            details=payload,
        )
        return "\n".join(lines), payload, trace

    # ------------------------------------------------------------------
    # Specialist 3: Knowledge Agent (RAG)
    # ------------------------------------------------------------------
    def _run_knowledge(self, query: str) -> tuple[str, list[dict[str, Any]], AgentTraceStep]:
        t0 = time.perf_counter()
        chunks = self.rag_engine.retrieve(query=query, top_k=4)
        citations = [c.to_dict() for c in chunks]
        unique_files = sorted(set(c.source_file for c in chunks))

        if chunks:
            lines = ["**Retrieved Policy Rules (ChromaDB Semantic Search)**:"]
            for c in chunks:
                lines.append(f"- **{c.citation}** *(similarity {c.similarity_score:.2f})*: {c.text}")
        else:
            lines = ["No relevant policy excerpts found in Knowledge Base."]

        latency = int((time.perf_counter() - t0) * 1000)
        trace = AgentTraceStep(
            agent_name="Knowledge Agent (RAG)",
            role="Policy Retrieval & Citations",
            icon="📚",
            status="completed",
            latency_ms=latency,
            summary=f"Retrieved {len(chunks)} cited policy chunk(s) from {', '.join(unique_files) or 'none'}.",
            tools_used=[f"ChromaDB ({self.rag_engine.backend})", self.rag_engine.embedding_model_name],
            details={"citations": unique_files, "num_chunks": len(chunks)},
        )
        return "\n".join(lines), citations, trace

    # ------------------------------------------------------------------
    # Specialist 4: Recommender Agent
    # ------------------------------------------------------------------
    def _run_recommender(
        self, query: str, analyst_report: str, classifier_payload: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], AgentTraceStep]:
        t0 = time.perf_counter()
        prod_defects = defect_rates_by_product(self.orders_df, self.classified_reviews_df)
        city_issues = issue_breakdown_by_city(self.orders_df, self.classified_reviews_df)
        rev_counts = self.classified_reviews_df["issue_category"].value_counts().to_dict()

        top_defect = prod_defects.iloc[0] if not prod_defects.empty else None
        worst_delivery_city = (
            city_issues.sort_values("delivery_issue_rate_pct", ascending=False).iloc[0]
            if not city_issues.empty
            else None
        )

        recommendations: list[dict[str, Any]] = []
        if top_defect is not None:
            recommendations.append(
                {
                    "priority": "P0",
                    "area": "Product Quality & QA",
                    "action": (
                        f"Launch supplier QA audit and batch inspection for **{top_defect['product_name']}** "
                        f"({top_defect['category']}), which shows the highest defect rate "
                        f"({top_defect['defect_rate_of_reviews_pct']:.1f}% of reviews, {int(top_defect['Product Defect'])} defects)."
                    ),
                    "policy_basis": "Warranty_Policy.txt (7-day replacement; 6m Audio / 12m other warranty repair)",
                    "expected_impact": "Reduce defect-driven replacements & warranty repair cost by 25–35%",
                    "owner": "Supply Chain & QA Team",
                }
            )
        if worst_delivery_city is not None:
            recommendations.append(
                {
                    "priority": "P1",
                    "area": "Courier & Logistics SLA",
                    "action": (
                        f"Audit courier partner performance in **{worst_delivery_city['city']}** "
                        f"({int(worst_delivery_city['Delivery Issue'])} delivery complaints, "
                        f"{worst_delivery_city['delivery_issue_rate_pct']:.1f}% of city reviews) and enforce proactive tracking alerts."
                    ),
                    "policy_basis": "Delivery_Policy.txt (2–4 days KHI/LHR; 3–6 days ISB/MUL/PEW)",
                    "expected_impact": "Cut late-delivery escalations by 20–30% and improve CSAT",
                    "owner": "Logistics Operations",
                }
            )
        if rev_counts.get("Billing Issue", 0) > 0:
            recommendations.append(
                {
                    "priority": "P1",
                    "area": "Billing & Refund Automation",
                    "action": (
                        f"Deploy automated duplicate-charge detection and refund status notifications "
                        f"to resolve the {rev_counts.get('Billing Issue', 0)} billing complaints faster within the 5–7 business day SLA."
                    ),
                    "policy_basis": "Billing_Policy.txt (5–7 business days refund; both transaction refs)",
                    "expected_impact": "Eliminate repeat refund follow-up tickets by 40%+",
                    "owner": "Finance & Payments",
                }
            )
        if rev_counts.get("Fulfillment Issue", 0) > 0:
            recommendations.append(
                {
                    "priority": "P2",
                    "area": "Warehouse Pack-Out Verification",
                    "action": (
                        f"Introduce barcode scan-to-pack verification and photo proof before dispatch "
                        f"to curb {rev_counts.get('Fulfillment Issue', 0)} missing/wrong-item/colour complaints."
                    ),
                    "policy_basis": "Order_Fulfillment.txt (48-hour reporting with order ID & photos)",
                    "expected_impact": "Lower fulfillment error disputes by 50%",
                    "owner": "Fulfillment Warehouse",
                }
            )

        latency = int((time.perf_counter() - t0) * 1000)
        trace = AgentTraceStep(
            agent_name="Recommender Agent",
            role="Strategic Action Planning",
            icon="💡",
            status="completed",
            latency_ms=latency,
            summary=f"Generated {len(recommendations)} prioritized P0/P1/P2 recommendations anchored in data & policies.",
            tools_used=["Impact Prioritizer", "Policy SLA Mapper"],
            details={"count": len(recommendations)},
        )
        return recommendations, trace

    # ------------------------------------------------------------------
    # Public orchestration entry point
    # ------------------------------------------------------------------
    def run(
        self,
        query: str,
        api_key: str | None = None,
        model: str | None = None,
    ) -> MultiAgentResult:
        t_total = time.perf_counter()
        key = (api_key or os.getenv("GROQ_API_KEY", "")).strip() or None
        chosen_model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

        selected, routing_note, manager_trace = self._route_with_manager(query, key, chosen_model)
        traces: list[AgentTraceStep] = [manager_trace]
        analyst_report = ""
        classifier_report = ""
        knowledge_report = ""
        citations: list[dict[str, Any]] = []
        recommendations: list[dict[str, Any]] = []
        chart_specs: list[dict[str, Any]] = []
        classifier_payload: dict[str, Any] = {}

        if "data_analyst" in selected:
            analyst_report, chart_specs, tr = self._run_data_analyst(query)
            traces.append(tr)
        if "classifier" in selected:
            classifier_report, classifier_payload, tr = self._run_classifier(query, key, chosen_model)
            traces.append(tr)
        if "knowledge" in selected:
            knowledge_report, citations, tr = self._run_knowledge(query)
            traces.append(tr)
        if "recommender" in selected:
            recommendations, tr = self._run_recommender(query, analyst_report, classifier_payload)
            traces.append(tr)

        # Synthesis step by Manager Agent
        final_answer = ""
        mode = "local-multi-agent"
        if key:
            try:
                from groq import Groq

                client = Groq(api_key=key)
                rec_text = "\n".join(
                    f"- [{r['priority']}] {r['area']}: {r['action']} (Basis: {r['policy_basis']}; Impact: {r['expected_impact']})"
                    for r in recommendations
                )
                synth_prompt = f"""User Question: {query}

=== DATA ANALYST AGENT OUTPUT ===
{analyst_report or 'Not invoked.'}

=== CLASSIFIER AGENT OUTPUT ===
{classifier_report or 'Not invoked.'}

=== KNOWLEDGE AGENT (RAG) OUTPUT ===
{knowledge_report or 'Not invoked.'}

=== RECOMMENDER AGENT OUTPUT ===
{rec_text or 'Not invoked.'}

Synthesize a crisp, executive-ready answer using ONLY the verified numbers and policy citations above.
Rules:
1. Never invent any numbers, percentages, or policies.
2. Cite exact policy filenames in square brackets (e.g., [Warranty_Policy.txt]).
3. Format cleanly with short headings and bullet points.
4. Highlight concrete PKR figures, defect/return rates, and prioritized actions when relevant."""

                resp = client.chat.completions.create(
                    model=chosen_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are the Manager Agent synthesizing insights from a 5-agent "
                                "Retail Intelligence System. Be accurate, decisive, executive-ready, and grounded."
                            ),
                        },
                        {"role": "user", "content": synth_prompt},
                    ],
                    temperature=0.15,
                    max_tokens=900,
                )
                final_answer = resp.choices[0].message.content.strip()
                mode = f"groq-llm ({chosen_model})"
            except Exception as exc:
                final_answer = (
                    f"> *Groq API call failed ({exc}) — displaying verified local multi-agent synthesis.*\n\n"
                    + self._build_local_synthesis(
                        query, analyst_report, classifier_report, knowledge_report, recommendations
                    )
                )
                mode = "local-multi-agent (llm-fallback)"
        else:
            final_answer = self._build_local_synthesis(
                query, analyst_report, classifier_report, knowledge_report, recommendations
            )

        total_latency = int((time.perf_counter() - t_total) * 1000)
        return MultiAgentResult(
            query=query,
            final_answer=final_answer,
            agents_invoked=["Manager Agent"] + [t.agent_name for t in traces[1:]],
            trace=traces,
            citations=citations,
            recommendations=recommendations,
            chart_specs=chart_specs,
            mode=mode,
            total_latency_ms=total_latency,
        )

    def _build_local_synthesis(
        self,
        query: str,
        analyst_report: str,
        classifier_report: str,
        knowledge_report: str,
        recommendations: list[dict[str, Any]],
    ) -> str:
        sections: list[str] = []
        if classifier_report:
            sections.append(f"### 🏷️ Review Classification & Triage\n{classifier_report}")
        if analyst_report:
            # Show the crisp bullet header (before full raw dump)
            headline = analyst_report.split("### VERIFIED RETAIL METRICS SNAPSHOT")[0].strip()
            sections.append(f"### 📊 Data Analyst Findings\n{headline}")
        if knowledge_report:
            sections.append(f"### 📚 Cited Policy Rules\n{knowledge_report}")
        if recommendations:
            rec_lines = [
                f"- **[{r['priority']}] {r['area']}** — {r['action']}\n"
                f"  *Policy*: `{r['policy_basis']}` · *Expected Impact*: {r['expected_impact']} · *Owner*: {r['owner']}"
                for r in recommendations
            ]
            sections.append("### 💡 Recommended Action Plan\n" + "\n".join(rec_lines))

        if not sections:
            sections.append(f"Processed query: *{query}*. No specialist outputs were generated.")
        return "\n\n".join(sections)
