from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from backend.app.core.config import get_settings
from backend.app.core.security import build_safe_prompt, sanitize_untrusted_text
from backend.app.graph.graph_store import get_graph_store
from backend.app.rag.rag_engine import get_rag_engine

logger = logging.getLogger(__name__)


# ---- Structured Pydantic Outputs ----

class AnomalySignal(BaseModel):
    signal: str
    severity: str  # info | low | medium | high | critical
    evidence: str


class AgentTraceEntry(BaseModel):
    step: int
    node_name: str
    agent_title: str
    status: str  # completed | retried | failed | skipped
    attempt: int
    started_at: str
    duration_ms: float
    input_summary: str
    output_summary: str
    error: Optional[str] = None


class RiskSynthesis(BaseModel):
    final_risk_score: int = Field(ge=0, le=100)
    final_risk_level: str
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_evidence: List[str]
    contradicting_evidence: List[str]
    key_typologies: List[str]
    uncertainty_notes: List[str]


class InvestigationState(TypedDict, total=False):
    investigation_id: str
    transaction: Dict[str, Any]
    prediction: Dict[str, Any]
    deep_investigation: bool
    llm_mode: str
    iteration_count: int
    max_iterations: int
    max_retries: int
    retry_counts: Dict[str, int]
    last_error: Optional[str]
    failed_node: Optional[str]
    routing_decision: str
    # Agent outputs
    transaction_summary: Dict[str, Any]
    rag_findings: Dict[str, Any]
    graph_findings: Dict[str, Any]
    risk_assessment: Dict[str, Any]
    final_report: Dict[str, Any]
    # Human review & trace
    human_review_required: bool
    checkpoint_status: str
    findings: List[Dict[str, Any]]
    trace: List[Dict[str, Any]]


def _call_gemini_text(system_instructions: str, context: Dict[str, Any], untrusted_docs: Optional[List[str]] = None) -> Optional[str]:
    settings = get_settings()
    if not settings.has_gemini_key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        prompt = build_safe_prompt(system_instructions, context, untrusted_docs)
        resp = client.models.generate_content(model=settings.GEMINI_MODEL, contents=prompt)
        if resp and getattr(resp, "text", None):
            return resp.text.strip()
    except Exception as exc:
        logger.warning("Gemini API call failed; falling back to deterministic synthesis: %s", exc)
    return None


def _record_trace(
    state: InvestigationState,
    node_name: str,
    agent_title: str,
    status: str,
    started_at: str,
    t0: float,
    input_summary: str,
    output_summary: str,
    attempt: int = 1,
    error: Optional[str] = None,
) -> List[Dict[str, Any]]:
    trace = list(state.get("trace", []))
    entry = AgentTraceEntry(
        step=len(trace) + 1,
        node_name=node_name,
        agent_title=agent_title,
        status=status,
        attempt=attempt,
        started_at=started_at,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        input_summary=input_summary,
        output_summary=output_summary,
        error=error,
    )
    trace.append(entry.model_dump())
    return trace


# ---- Agent 1: Transaction Investigator ----

def transaction_investigator_node(state: InvestigationState) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    retries = dict(state.get("retry_counts", {}))
    attempt = retries.get("transaction_investigator", 0) + 1
    tx = state["transaction"]
    pred = state["prediction"]
    findings = list(state.get("findings", []))

    try:
        amount = float(tx.get("amount", 0.0))
        avg_amt = max(float(tx.get("customer_avg_amount", 90.0)), 1.0)
        std_amt = max(float(tx.get("customer_std_amount", 45.0)), 10.0)
        ratio = amount / avg_amt
        zscore = (amount - avg_amt) / std_amt
        geo = tx.get("geo_distance_km")
        delta = tx.get("time_since_prev_tx_min")
        freq = int(tx.get("tx_frequency_24h", 1))
        dev_known = int(tx.get("device_consistency", 1)) == 1
        is_online = int(tx.get("is_online", 0)) == 1
        hour = int(tx.get("hour", 12))
        cat = str(tx.get("merchant_category", "retail"))
        # Sanitize any free-text merchant name for prompt safety
        safe_merchant, inj_detected = sanitize_untrusted_text(str(tx.get("merchant_name", tx.get("merchant_id", ""))))

        anomalies: List[AnomalySignal] = []
        reassuring: List[str] = []

        if ratio >= 3.0 or zscore >= 2.8:
            anomalies.append(
                AnomalySignal(
                    signal="high_spending_deviation",
                    severity="high" if ratio >= 4.5 else "medium",
                    evidence=f"Amount ${amount:,.2f} is {ratio:.1f}x customer avg (${avg_amt:,.2f}, z={zscore:.1f}).",
                )
            )
        else:
            reassuring.append(f"Transaction amount (${amount:,.2f}) aligns with customer baseline (${avg_amt:,.2f}).")

        if not dev_known:
            anomalies.append(
                AnomalySignal(
                    signal="unseen_device",
                    severity="high" if is_online else "medium",
                    evidence=f"Device {tx.get('device_id')} has not been previously established for {tx.get('customer_id')}.",
                )
            )
        else:
            reassuring.append(f"Recognized trusted device ({tx.get('device_id')}).")

        if geo is not None and float(geo) >= 250:
            anomalies.append(
                AnomalySignal(
                    signal="large_geo_distance",
                    severity="high" if float(geo) >= 800 else "medium",
                    evidence=f"Geographic distance of {float(geo):.0f} km from prior activity.",
                )
            )
        elif geo is not None and float(geo) < 50:
            reassuring.append(f"Local geographic consistency ({float(geo):.1f} km).")

        if freq >= 5 or (delta is not None and float(delta) < 10):
            anomalies.append(
                AnomalySignal(
                    signal="elevated_velocity",
                    severity="high" if (freq >= 6 and (delta is not None and float(delta) < 10)) else "medium",
                    evidence=f"{freq} tx in trailing 24h; {delta if delta is not None else 'N/A'} min since previous tx.",
                )
            )
        else:
            reassuring.append(f"Normal transaction cadence ({freq} tx/24h).")

        if is_online and cat in {"crypto", "wire_transfer", "gift_cards", "electronics", "jewelry"}:
            anomalies.append(
                AnomalySignal(
                    signal="high_risk_cnp_category",
                    severity="medium",
                    evidence=f"Card-not-present order in elevated-risk category '{cat}'.",
                )
            )

        if hour in {0, 1, 2, 3, 4, 23}:
            anomalies.append(
                AnomalySignal(
                    signal="off_hours_activity",
                    severity="low",
                    evidence=f"Transaction occurred during off-peak hour ({hour:02d}:00 UTC).",
                )
            )

        if inj_detected:
            anomalies.append(
                AnomalySignal(
                    signal="prompt_injection_pattern_sanitized",
                    severity="medium",
                    evidence="Control-like text detected inside merchant metadata and neutralized.",
                )
            )

        shap_top = (pred.get("shap_explanation") or {}).get("top_features", [])[:5]
        shap_str = ", ".join(
            f"{f['label']} ({f['shap_value']:+.3f})" for f in shap_top
        ) or "No SHAP features available."

        summary_text = (
            f"Transaction {tx.get('transaction_id')} (${amount:,.2f} at {safe_merchant}, {cat}) "
            f"scored {pred.get('risk_score')}/100 ({pred.get('risk_category')}, "
            f"p={pred.get('fraud_probability'):.4f}) by {pred.get('model_name')} {pred.get('model_version')}. "
            f"Identified {len(anomalies)} anomaly signal(s) and {len(reassuring)} reassuring signal(s). "
            f"Top SHAP drivers: {shap_str}."
        )

        # Optional Gemini narrative enrichment
        llm_mode = state.get("llm_mode", "deterministic_fallback")
        gemini_note = _call_gemini_text(
            system_instructions=(
                "You are Agent 1 (Transaction Investigator) inside PayGuard AI. "
                "Write a crisp 2-3 sentence factual triage summary of this payment transaction "
                "and its ML/SHAP risk drivers. Stay strictly neutral and non-accusatory."
            ),
            context={
                "transaction": {k: tx.get(k) for k in ("transaction_id", "amount", "merchant_category", "is_online", "device_consistency", "geo_distance_km", "tx_frequency_24h", "time_since_prev_tx_min", "hour")},
                "merchant_name": safe_merchant,
                "prediction": {"risk_score": pred.get("risk_score"), "risk_category": pred.get("risk_category"), "fraud_probability": pred.get("fraud_probability"), "model_name": pred.get("model_name")},
                "top_shap": shap_top,
                "anomalies": [a.model_dump() for a in anomalies],
            },
        )
        if gemini_note:
            summary_text = gemini_note
            settings = get_settings()
            llm_mode = f"gemini ({settings.GEMINI_MODEL})"

        output = {
            "merchant_display": safe_merchant,
            "prompt_injection_sanitized": inj_detected,
            "amount_to_avg_ratio": round(ratio, 2),
            "spending_deviation_zscore": round(zscore, 2),
            "anomalies": [a.model_dump() for a in anomalies],
            "reassuring_signals": reassuring,
            "top_shap_features": shap_top,
            "summary": summary_text,
        }

        findings.append(
            {
                "agent_name": "Transaction Investigator",
                "finding_type": "transaction_triage",
                "severity": "high" if any(a.severity == "high" for a in anomalies) else ("medium" if anomalies else "info"),
                "summary": summary_text,
                "evidence": {"anomalies": output["anomalies"], "top_shap": shap_top},
            }
        )

        # Decide routing: deep investigation runs full 5-agent path; non-deep low-risk fast-tracks
        risk_score = int(pred.get("risk_score", 0))
        if not state.get("deep_investigation", True) and risk_score < 20 and len(anomalies) == 0:
            route = "fast_report"
        else:
            route = "knowledge_retrieval"

        trace = _record_trace(
            state,
            "transaction_investigator",
            "Agent 1 — Transaction Investigator",
            "completed",
            started_at,
            t0,
            f"tx={tx.get('transaction_id')}, amount=${amount:,.2f}, score={risk_score}",
            f"{len(anomalies)} anomalies, {len(reassuring)} reassuring signals; route={route}",
            attempt=attempt,
        )
        return {
            "transaction_summary": output,
            "findings": findings,
            "trace": trace,
            "llm_mode": llm_mode,
            "routing_decision": route,
            "last_error": None,
            "failed_node": None,
            "iteration_count": int(state.get("iteration_count", 0)) + 1,
        }
    except Exception as exc:
        retries["transaction_investigator"] = attempt
        trace = _record_trace(
            state,
            "transaction_investigator",
            "Agent 1 — Transaction Investigator",
            "failed",
            started_at,
            t0,
            f"tx={tx.get('transaction_id')}",
            "Error during transaction profiling",
            attempt=attempt,
            error=str(exc),
        )
        return {
            "retry_counts": retries,
            "trace": trace,
            "last_error": str(exc),
            "failed_node": "transaction_investigator",
            "iteration_count": int(state.get("iteration_count", 0)) + 1,
        }


# ---- Agent 2: Knowledge Retrieval Agent (RAG) ----

def knowledge_retrieval_node(state: InvestigationState) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    tx = state["transaction"]
    tx_sum = state.get("transaction_summary", {})
    findings = list(state.get("findings", []))

    try:
        anomaly_signals = [a["signal"] for a in tx_sum.get("anomalies", [])]
        terms = [str(tx.get("merchant_category", "")).replace("_", " ")]
        if "unseen_device" in anomaly_signals or "large_geo_distance" in anomaly_signals:
            terms.append("account takeover unseen device impossible travel")
        if "elevated_velocity" in anomaly_signals:
            terms.append("transaction velocity burst card testing")
        if "high_risk_cnp_category" in anomaly_signals or int(tx.get("is_online", 0)) == 1:
            terms.append("card not present fraud digital goods")
        if "high_spending_deviation" in anomaly_signals:
            terms.append("high value cash out spending deviation")
        terms.append("investigation procedures human review shared device IP false positives")
        rag_query = " ".join(terms)

        rag = get_rag_engine()
        search_res = rag.search(rag_query, top_k=4)
        passages = search_res.get("results", [])
        citations = [p["citation"] for p in passages]

        synthesis = (
            f"Retrieved {len(passages)} cited policy/typology passage(s) via {search_res.get('vector_store')} "
            f"in {search_res.get('latency_ms')} ms."
        )
        output = {
            "query": rag_query,
            "backend_mode": search_res.get("backend_mode"),
            "vector_store": search_res.get("vector_store"),
            "latency_ms": search_res.get("latency_ms"),
            "passages": passages,
            "citations": citations,
            "summary": synthesis,
        }

        findings.append(
            {
                "agent_name": "Knowledge Retrieval Agent",
                "finding_type": "rag_evidence",
                "severity": "info",
                "summary": synthesis,
                "evidence": {"query": rag_query, "citations": citations},
            }
        )
        trace = _record_trace(
            state,
            "knowledge_retrieval_agent",
            "Agent 2 — Knowledge Retrieval Agent",
            "completed",
            started_at,
            t0,
            f"query='{rag_query[:90]}...'",
            f"Retrieved {len(passages)} passages ({search_res.get('latency_ms')} ms) from {len({p['source_file'] for p in passages})} docs",
        )
        return {
            "rag_findings": output,
            "findings": findings,
            "trace": trace,
            "iteration_count": int(state.get("iteration_count", 0)) + 1,
        }
    except Exception as exc:
        trace = _record_trace(
            state,
            "knowledge_retrieval_agent",
            "Agent 2 — Knowledge Retrieval Agent",
            "failed",
            started_at,
            t0,
            "RAG search",
            "RAG retrieval failed; continuing with empty citations",
            error=str(exc),
        )
        return {
            "rag_findings": {"query": "", "passages": [], "citations": [], "error": str(exc)},
            "trace": trace,
            "iteration_count": int(state.get("iteration_count", 0)) + 1,
        }


# ---- Agent 3: Graph Investigation Agent (Neo4j / NetworkX) ----

def graph_investigation_node(state: InvestigationState) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    tx = state["transaction"]
    findings = list(state.get("findings", []))

    try:
        graph_store = get_graph_store()
        graph_res = graph_store.investigate_transaction(tx)
        n_signals = len(graph_res.get("signals", []))

        summary = (
            f"Queried knowledge graph ({graph_res.get('backend_mode')}): "
            f"device linked to {graph_res['device_analysis']['linked_customer_count']} account(s), "
            f"IP linked to {graph_res['ip_analysis']['linked_customer_count']} account(s), "
            f"merchant has {graph_res['merchant_analysis']['flagged_count']} flagged tx. "
            f"Graph investigative score: {graph_res['graph_risk_score']}/100. "
            f"({n_signals} structural signal(s))."
        )
        graph_res["summary"] = summary

        findings.append(
            {
                "agent_name": "Graph Investigation Agent",
                "finding_type": "graph_evidence",
                "severity": "high" if any(s["severity"] == "high" for s in graph_res["signals"]) else ("medium" if graph_res["signals"] else "info"),
                "summary": summary,
                "evidence": {
                    "graph_risk_score": graph_res["graph_risk_score"],
                    "signals": graph_res["signals"],
                },
            }
        )
        trace = _record_trace(
            state,
            "graph_investigation_agent",
            "Agent 3 — Graph Investigation Agent",
            "completed",
            started_at,
            t0,
            f"dev={tx.get('device_id')}, ip={tx.get('ip_address')}, merch={tx.get('merchant_id')}",
            f"graph_score={graph_res['graph_risk_score']}/100, {n_signals} signals ({graph_res.get('backend_mode')})",
        )
        return {
            "graph_findings": graph_res,
            "findings": findings,
            "trace": trace,
            "iteration_count": int(state.get("iteration_count", 0)) + 1,
        }
    except Exception as exc:
        trace = _record_trace(
            state,
            "graph_investigation_agent",
            "Agent 3 — Graph Investigation Agent",
            "failed",
            started_at,
            t0,
            f"tx={tx.get('transaction_id')}",
            "Graph lookup failed; continuing without graph score boost",
            error=str(exc),
        )
        return {
            "graph_findings": {"graph_risk_score": 0, "signals": [], "error": str(exc)},
            "trace": trace,
            "iteration_count": int(state.get("iteration_count", 0)) + 1,
        }


# ---- Agent 4: Risk Analysis Agent ----

def risk_analysis_node(state: InvestigationState) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    pred = state["prediction"]
    tx_sum = state.get("transaction_summary", {})
    rag = state.get("rag_findings", {})
    graph = state.get("graph_findings", {})
    findings = list(state.get("findings", []))

    ml_score = int(pred.get("risk_score", 0))
    graph_score = int(graph.get("graph_risk_score", 0))

    # Weighted evidence fusion (ML model remains primary; graph adds corroborative context)
    combined_score = int(round(min(100, max(0, 0.72 * ml_score + 0.28 * graph_score))))
    if combined_score >= 80:
        level = "Critical"
    elif combined_score >= 60:
        level = "High"
    elif combined_score >= 30:
        level = "Medium"
    else:
        level = "Low"

    supporting: List[str] = []
    contradicting: List[str] = []
    typologies: List[str] = []
    uncertainties: List[str] = []

    if ml_score >= 60:
        supporting.append(
            f"ML model ({pred.get('model_name')} {pred.get('model_version')}) assigned elevated fraud probability "
            f"{pred.get('fraud_probability'):.1%} ({ml_score}/100)."
        )
    else:
        contradicting.append(
            f"ML model assigned modest/low fraud probability {pred.get('fraud_probability'):.1%} ({ml_score}/100)."
        )

    for a in tx_sum.get("anomalies", []):
        if a["severity"] in ("high", "critical", "medium"):
            supporting.append(f"[{a['signal']}] {a['evidence']}")
            if "device" in a["signal"] or "geo" in a["signal"]:
                typologies.append("Account Takeover (ATO)")
            elif "velocity" in a["signal"]:
                typologies.append("Transaction Velocity / Card Testing")
            elif "cnp" in a["signal"]:
                typologies.append("Card-Not-Present Fraud")
            elif "spending" in a["signal"]:
                typologies.append("High-Value Cash-Out")

    for r_sig in tx_sum.get("reassuring_signals", []):
        contradicting.append(r_sig)

    for gs in graph.get("signals", []):
        if gs["severity"] in ("high", "medium"):
            supporting.append(f"[graph:{gs['type']}] {gs['summary']}")
            if gs["type"] in ("shared_device", "shared_ip"):
                typologies.append("Shared Infrastructure / Potential Fraud Ring")
                uncertainties.append(
                    "Shared devices or IPs may reflect benign households, corporate networks, VPNs, or CGNAT."
                )

    if not graph.get("signals"):
        contradicting.append("No multi-account shared device, IP, or suspicious merchant cluster links observed.")

    # Negative SHAP contributors are explicit contradicting/reassuring signals
    neg_shap = (pred.get("shap_explanation") or {}).get("negative_contributors", [])[:3]
    for ns in neg_shap:
        contradicting.append(
            f"SHAP risk-reducing factor: {ns['label']} ({ns['shap_value']:+.3f})."
        )

    if not typologies:
        typologies = ["Routine Payment Activity (No Strong Fraud Typology Matched)"]
    else:
        typologies = list(dict.fromkeys(typologies))

    if rag.get("passages"):
        uncertainties.append(
            "Typology matches are grounded in historical guidance documents and require transaction-specific corroboration."
        )
    if state["transaction"].get("geo_distance_km") is None or state["transaction"].get("time_since_prev_tx_min") is None:
        uncertainties.append("One or more telemetry fields were missing and imputed using training medians.")

    # Calibrated confidence based on agreement between ML, anomalies, and graph
    agreement = 0.55
    if (ml_score >= 60 and graph_score >= 45) or (ml_score < 35 and graph_score < 35):
        agreement = 0.86
    elif abs(ml_score - graph_score) <= 25:
        agreement = 0.72
    else:
        agreement = 0.61
        uncertainties.append(
            f"Divergence between ML score ({ml_score}) and graph signal score ({graph_score}) lowers certainty."
        )

    assessment = RiskSynthesis(
        final_risk_score=combined_score,
        final_risk_level=level,
        confidence=round(agreement, 2),
        supporting_evidence=supporting,
        contradicting_evidence=contradicting,
        key_typologies=typologies,
        uncertainty_notes=uncertainties,
    ).model_dump()

    human_review_required = level in ("High", "Critical") or (level == "Medium" and graph_score >= 45)

    findings.append(
        {
            "agent_name": "Risk Analysis Agent",
            "finding_type": "risk_assessment",
            "severity": "critical" if level == "Critical" else ("high" if level == "High" else ("medium" if level == "Medium" else "info")),
            "summary": (
                f"Fused risk score {combined_score}/100 ({level}, confidence {agreement:.0%}); "
                f"{len(supporting)} supporting vs {len(contradicting)} contradicting items. "
                f"Human review required: {human_review_required}."
            ),
            "evidence": assessment,
        }
    )

    trace = _record_trace(
        state,
        "risk_analysis_agent",
        "Agent 4 — Risk Analysis Agent",
        "completed",
        started_at,
        t0,
        f"ml_score={ml_score}, graph_score={graph_score}, rag_docs={len(rag.get('passages', []))}",
        f"final={combined_score}/100 ({level}), conf={agreement:.0%}, human_review={human_review_required}",
    )
    return {
        "risk_assessment": assessment,
        "human_review_required": human_review_required,
        "checkpoint_status": "awaiting_human_review" if human_review_required else "routine_logged",
        "findings": findings,
        "trace": trace,
        "iteration_count": int(state.get("iteration_count", 0)) + 1,
    }


# ---- Agent 5: Report Generation Agent ----

def report_generation_node(state: InvestigationState) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    tx = state["transaction"]
    pred = state["prediction"]
    tx_sum = state.get("transaction_summary", {})
    rag = state.get("rag_findings", {})
    graph = state.get("graph_findings", {})
    risk = state.get("risk_assessment") or {
        "final_risk_score": int(pred.get("risk_score", 0)),
        "final_risk_level": pred.get("risk_category", "Low"),
        "confidence": 0.80,
        "supporting_evidence": [],
        "contradicting_evidence": tx_sum.get("reassuring_signals", []),
        "key_typologies": ["Routine Payment Activity"],
        "uncertainty_notes": [],
    }
    human_review = bool(state.get("human_review_required", False))
    findings = list(state.get("findings", []))
    llm_mode = state.get("llm_mode", "deterministic_fallback")

    recommended_action = (
        "PRIORITY HUMAN ESCALATION (L2 Fraud Analyst Review) — Do not execute automated block."
        if risk["final_risk_level"] == "Critical"
        else (
            "HUMAN ANALYST REVIEW RECOMMENDED — Consider out-of-band step-up verification after specialist check."
            if human_review
            else "NO ESCALATION REQUIRED — Standard passive monitoring; preserve audit record."
        )
    )

    # Attempt genuine Gemini report generation if API key is configured
    gemini_report = _call_gemini_text(
        system_instructions=(
            "You are Agent 5 (Report Generation Agent) for PayGuard AI, an enterprise fraud investigation copilot. "
            "Produce a concise, objective Markdown investigation report with sections: "
            "## Executive Summary, ## Supporting Evidence, ## Contradicting Evidence, "
            "## Graph & Policy Context, ## Human Review Recommendation. "
            "Cite source filenames from untrusted_evidence in brackets. "
            "Never accuse customers of crime or recommend autonomous account freezing."
        ),
        context={
            "transaction_id": tx.get("transaction_id"),
            "amount": tx.get("amount"),
            "merchant_category": tx.get("merchant_category"),
            "ml_prediction": {
                "score": pred.get("risk_score"),
                "probability": pred.get("fraud_probability"),
                "model": pred.get("model_name"),
                "version": pred.get("model_version"),
            },
            "risk_assessment": risk,
            "graph_signals": graph.get("signals", []),
            "human_review_required": human_review,
        },
        untrusted_docs=[
            f"[{p['source_file']} | {p['section']}] {p['text'][:350]}"
            for p in rag.get("passages", [])
        ],
    )

    if gemini_report:
        settings = get_settings()
        llm_mode = f"gemini ({settings.GEMINI_MODEL})"
        report_md = gemini_report
    else:
        supp_lines = "\n".join(f"- {s}" for s in risk["supporting_evidence"]) or "- None identified."
        contra_lines = "\n".join(f"- {c}" for c in risk["contradicting_evidence"]) or "- None identified."
        unc_lines = "\n".join(f"- {u}" for u in risk["uncertainty_notes"]) or "- Standard model uncertainty applies."
        cite_lines = "\n".join(
            f"- `{p['source_file']}` — *{p['section']}* (score: {p['score']})"
            for p in rag.get("passages", [])
        ) or "- No external policy passages retrieved."
        graph_lines = "\n".join(
            f"- **{s['type']}** ({s['severity']}): {s['summary']}"
            for s in graph.get("signals", [])
        ) or "- No elevated multi-account cluster signals detected."

        report_md = (
            f"# Investigation Report — `{tx.get('transaction_id')}`\n\n"
            f"> **Generation Mode:** `deterministic_fallback` *(Set `GEMINI_API_KEY` in `.env` for live Gemini synthesis. "
            f"All ML scores, SHAP attributions, RAG passages, and graph findings below are real computed outputs.)*\n\n"
            f"## Executive Summary\n"
            f"- **Transaction:** `{tx.get('transaction_id')}` | **Amount:** `${float(tx.get('amount', 0)):,.2f}` | "
            f"**Merchant:** {tx_sum.get('merchant_display', tx.get('merchant_id'))} (`{tx.get('merchant_category')}`)\n"
            f"- **ML Risk Score:** {pred.get('risk_score')}/100 ({pred.get('risk_category')}, "
            f"p={float(pred.get('fraud_probability', 0)):.2%}) via `{pred.get('model_name')}` `{pred.get('model_version')}`\n"
            f"- **Fused Investigation Score:** **{risk['final_risk_score']}/100 ({risk['final_risk_level']})** "
            f"| **Confidence:** {risk['confidence']:.0%}\n"
            f"- **Matched Typologies:** {', '.join(risk['key_typologies'])}\n"
            f"- **Human Review Required:** **{'YES' if human_review else 'NO'}**\n\n"
            f"## Supporting Evidence\n{supp_lines}\n\n"
            f"## Contradicting / Mitigating Evidence\n{contra_lines}\n\n"
            f"## Knowledge Graph Findings ({graph.get('backend_mode', 'N/A')})\n"
            f"{graph_lines}\n\n"
            f"*Caveat: Shared devices or IP addresses are investigative signals — not proof of fraud.*\n\n"
            f"## Cited Knowledge Base Evidence (RAG)\n{cite_lines}\n\n"
            f"## Residual Uncertainty & Limitations\n{unc_lines}\n\n"
            f"## Recommendation\n"
            f"**{recommended_action}**\n\n"
            f"*Policy Guardrail: PayGuard AI provides decision support only and never autonomously blocks transactions or freezes accounts.*\n"
        )

    final_report = {
        "executive_summary": (
            f"Risk {risk['final_risk_score']}/100 ({risk['final_risk_level']}), "
            f"confidence {risk['confidence']:.0%}. {recommended_action}"
        ),
        "recommended_action": recommended_action,
        "human_review_required": human_review,
        "llm_mode": llm_mode,
        "citations": rag.get("citations", []),
        "report_markdown": report_md,
    }

    findings.append(
        {
            "agent_name": "Report Generation Agent",
            "finding_type": "final_report",
            "severity": "info",
            "summary": final_report["executive_summary"],
            "evidence": {"llm_mode": llm_mode, "recommended_action": recommended_action},
        }
    )
    trace = _record_trace(
        state,
        "report_generation_agent",
        "Agent 5 — Report Generation Agent",
        "completed",
        started_at,
        t0,
        f"risk_level={risk['final_risk_level']}, citations={len(rag.get('citations', []))}",
        f"Report generated ({llm_mode}); human_review={human_review}",
    )
    return {
        "final_report": final_report,
        "risk_assessment": risk,
        "llm_mode": llm_mode,
        "findings": findings,
        "trace": trace,
        "iteration_count": int(state.get("iteration_count", 0)) + 1,
    }


# ---- Conditional Routing Functions ----

def route_after_triage(state: InvestigationState) -> str:
    # Bounded loop protection
    if int(state.get("iteration_count", 0)) >= int(state.get("max_iterations", 12)):
        return "report_generation_agent"
    # Retry failed node up to max_retries
    if state.get("failed_node") == "transaction_investigator":
        retries = state.get("retry_counts", {}).get("transaction_investigator", 0)
        if retries <= int(state.get("max_retries", 2)):
            return "transaction_investigator"
        return "report_generation_agent"
    # Optional fast track for clearly low-risk routine triage
    if state.get("routing_decision") == "fast_report":
        return "report_generation_agent"
    return "knowledge_retrieval_agent"


def build_investigation_graph():
    builder = StateGraph(InvestigationState)

    builder.add_node("transaction_investigator", transaction_investigator_node)
    builder.add_node("knowledge_retrieval_agent", knowledge_retrieval_node)
    builder.add_node("graph_investigation_agent", graph_investigation_node)
    builder.add_node("risk_analysis_agent", risk_analysis_node)
    builder.add_node("report_generation_agent", report_generation_node)

    builder.add_edge(START, "transaction_investigator")
    builder.add_conditional_edges(
        "transaction_investigator",
        route_after_triage,
        {
            "transaction_investigator": "transaction_investigator",
            "knowledge_retrieval_agent": "knowledge_retrieval_agent",
            "report_generation_agent": "report_generation_agent",
        },
    )
    builder.add_edge("knowledge_retrieval_agent", "graph_investigation_agent")
    builder.add_edge("graph_investigation_agent", "risk_analysis_agent")
    builder.add_edge("risk_analysis_agent", "report_generation_agent")
    builder.add_edge("report_generation_agent", END)

    return builder.compile()


_compiled_graph = None


def get_investigation_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_investigation_graph()
    return _compiled_graph


def run_investigation(
    transaction: Dict[str, Any],
    prediction: Dict[str, Any],
    deep_investigation: bool = True,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Execute the full LangGraph 5-agent investigation pipeline."""
    t0 = time.perf_counter()
    inv_id = f"INV_{uuid.uuid4().hex[:10].upper()}"
    initial_state: InvestigationState = {
        "investigation_id": inv_id,
        "transaction": transaction,
        "prediction": prediction,
        "deep_investigation": deep_investigation,
        "llm_mode": "deterministic_fallback",
        "iteration_count": 0,
        "max_iterations": 12,
        "max_retries": max_retries,
        "retry_counts": {},
        "last_error": None,
        "failed_node": None,
        "routing_decision": "knowledge_retrieval",
        "findings": [],
        "trace": [],
        "human_review_required": False,
        "checkpoint_status": "in_progress",
    }

    graph = get_investigation_graph()
    final_state = graph.invoke(initial_state)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    risk = final_state.get("risk_assessment", {})
    report = final_state.get("final_report", {})
    return {
        "investigation_id": inv_id,
        "transaction_id": transaction.get("transaction_id"),
        "status": "awaiting_human_review" if final_state.get("human_review_required") else "completed",
        "llm_mode": final_state.get("llm_mode", "deterministic_fallback"),
        "final_risk_level": risk.get("final_risk_level", prediction.get("risk_category", "Low")),
        "final_risk_score": int(risk.get("final_risk_score", prediction.get("risk_score", 0))),
        "confidence": float(risk.get("confidence", 0.7)),
        "human_review_required": bool(final_state.get("human_review_required", False)),
        "checkpoint_status": final_state.get("checkpoint_status", "routine_logged"),
        "final_report_md": report.get("report_markdown", ""),
        "summary": {
            "transaction_summary": final_state.get("transaction_summary", {}),
            "rag_findings": final_state.get("rag_findings", {}),
            "graph_findings": final_state.get("graph_findings", {}),
            "risk_assessment": risk,
            "final_report": report,
        },
        "findings": final_state.get("findings", []),
        "trace": final_state.get("trace", []),
        "total_duration_ms": total_ms,
    }
