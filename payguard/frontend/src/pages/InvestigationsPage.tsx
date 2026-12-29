import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  Bot,
  CheckCircle2,
  Clock,
  FileText,
  GitBranch,
  Network,
  Play,
  Scale,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { api } from "../services/api";
import type { InvestigationDetail, InvestigationListItem } from "../types";
import { formatTime, RiskBadge } from "../components/RiskBadge";
import { MarkdownView } from "../components/MarkdownView";

interface InvestigationsPageProps {
  launchTxId?: string | null;
  onLaunchHandled?: () => void;
  onExploreGraph: (entityId: string) => void;
}

const AGENT_META = [
  { key: "transaction_investigator", title: "Transaction Investigator", icon: Bot },
  { key: "knowledge_retrieval_agent", title: "Knowledge Retrieval", icon: BookOpen },
  { key: "graph_investigation_agent", title: "Graph Investigation", icon: Network },
  { key: "risk_analysis_agent", title: "Risk Analysis", icon: Scale },
  { key: "report_generation_agent", title: "Report Generation", icon: FileText },
];

export function InvestigationsPage({
  launchTxId,
  onLaunchHandled,
  onExploreGraph,
}: InvestigationsPageProps) {
  const [list, setList] = useState<InvestigationListItem[]>([]);
  const [active, setActive] = useState<InvestigationDetail | null>(null);
  const [txInput, setTxInput] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<"report" | "rag" | "graph" | "trace" | "agents">("report");
  const [reviewNotes, setReviewNotes] = useState("");
  const [reviewBusy, setReviewBusy] = useState(false);
  const [candidateTxs, setCandidateTxs] = useState<Array<{ id: string; score: number; amount: number; cat: string }>>([]);

  const refreshList = async (selectId?: string) => {
    const res = await api.listInvestigations();
    setList(res.items);
    const targetId = selectId || active?.id || res.items[0]?.id;
    if (targetId) {
      const d = await api.getInvestigation(targetId);
      setActive(d);
    }
  };

  useEffect(() => {
    refreshList();
    api
      .listTransactions({ sort_by: "risk_score", sort_dir: "desc", page_size: 12 })
      .then((res) => {
        setCandidateTxs(
          res.items.map((x) => ({
            id: x.transaction_id,
            score: x.risk_score ?? 0,
            amount: x.amount,
            cat: x.merchant_category,
          }))
        );
        if (!txInput && res.items[0]) setTxInput(res.items[0].transaction_id);
      })
      .catch(() => {});
  }, []);

  const runNew = async (txId: string) => {
    if (!txId.trim()) return;
    setRunning(true);
    setError(null);
    try {
      const created = await api.startInvestigation(txId.trim(), true);
      setActive(created);
      setTab("report");
      await refreshList(created.id);
    } catch (err: any) {
      setError(err.message || "Failed to execute investigation workflow.");
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    if (launchTxId) {
      setTxInput(launchTxId);
      runNew(launchTxId);
      onLaunchHandled?.();
    }
  }, [launchTxId]);

  const handleSelect = async (id: string) => {
    const d = await api.getInvestigation(id);
    setActive(d);
    setReviewNotes(d.human_review_notes || "");
  };

  const handleReview = async (decision: string) => {
    if (!active) return;
    setReviewBusy(true);
    try {
      await api.submitReview(active.id, decision, reviewNotes);
      const updated = await api.getInvestigation(active.id);
      setActive(updated);
      await refreshList(active.id);
    } finally {
      setReviewBusy(false);
    }
  };

  const completedNodes = new Set((active?.trace || []).filter((t) => t.status === "completed").map((t) => t.node_name));
  const risk = active?.summary?.risk_assessment;
  const rag = active?.summary?.rag_findings;
  const graph = active?.summary?.graph_findings;

  return (
    <div className="grid gap-5 lg:grid-cols-12">
      {/* Left rail: launcher + case history */}
      <div className="space-y-4 lg:col-span-4 xl:col-span-3">
        <div className="panel-card rounded-xl p-4 space-y-3">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-sky-300">
              Start New Investigation
            </h3>
            <p className="mt-0.5 text-[11px] text-slate-400">
              Executes 5-agent LangGraph pipeline with SHAP, FAISS RAG &amp; Graph analysis.
            </p>
          </div>
          <select
            value={txInput}
            onChange={(e) => setTxInput(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-2 font-mono text-xs text-slate-200 focus:border-sky-500/60 focus:outline-none"
          >
            {candidateTxs.map((c) => (
              <option key={c.id} value={c.id}>
                {c.id} · Score {c.score} · ${c.amount.toFixed(0)} ({c.cat})
              </option>
            ))}
          </select>
          <input
            value={txInput}
            onChange={(e) => setTxInput(e.target.value)}
            placeholder="Or enter TXN_..."
            className="w-full rounded-lg border border-slate-800 bg-navy-950 px-3 py-1.5 font-mono text-xs text-slate-200 placeholder-slate-600 focus:border-sky-500/60 focus:outline-none"
          />
          <button
            disabled={running || !txInput.trim()}
            onClick={() => runNew(txInput)}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-sky-500 px-3 py-2 text-xs font-semibold text-navy-950 transition hover:bg-sky-400 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {running ? "Running 5 Agents..." : "Run Investigation"}
          </button>
          {error && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-2.5 text-[11px] text-rose-300">
              {error}
            </div>
          )}
        </div>

        <div className="panel-card rounded-xl p-3">
          <div className="mb-2 px-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Persisted Cases ({list.length})
          </div>
          <div className="max-h-[520px] space-y-1.5 overflow-y-auto pr-1">
            {list.map((inv) => {
              const isSelected = active?.id === inv.id;
              return (
                <button
                  key={inv.id}
                  onClick={() => handleSelect(inv.id)}
                  className={`w-full rounded-lg border p-2.5 text-left transition ${
                    isSelected
                      ? "border-sky-500/50 bg-sky-500/10"
                      : "border-slate-800/80 bg-navy-950/50 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[11px] font-semibold text-slate-100">
                      {inv.transaction_id}
                    </span>
                    <RiskBadge category={inv.final_risk_level} score={inv.final_risk_score} />
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-500">
                    <span className="font-mono">{inv.id}</span>
                    <span>{inv.human_review_decision ? inv.human_review_decision.replace(/_/g, " ") : inv.status.replace(/_/g, " ")}</span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Main investigation workspace */}
      <div className="space-y-4 lg:col-span-8 xl:col-span-9">
        {!active ? (
          <div className="panel-card rounded-xl p-12 text-center text-sm text-slate-400">
            Select a persisted investigation or launch a new 5-agent workflow.
          </div>
        ) : (
          <>
            {/* Top summary & 5-Agent Stepper */}
            <div className="panel-card rounded-xl p-5 space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs text-sky-400">{active.id}</span>
                    <span className="text-slate-600">•</span>
                    <span className="font-mono text-xs text-slate-300">{active.transaction_id}</span>
                    <span
                      className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
                        active.llm_mode.startsWith("gemini")
                          ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                          : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                      }`}
                    >
                      LLM: {active.llm_mode}
                    </span>
                  </div>
                  <h2 className="mt-1.5 text-lg font-semibold text-white">
                    Multi-Agent Investigation Workbench
                  </h2>
                  <p className="mt-0.5 text-xs text-slate-400">
                    Executed in {active.total_duration_ms.toFixed(1)} ms · Confidence{" "}
                    <strong className="text-slate-200">{Math.round(active.confidence * 100)}%</strong> ·{" "}
                    {formatTime(active.created_at)}
                  </p>
                </div>

                <div className="flex items-center gap-3">
                  <div className="rounded-lg border border-slate-800 bg-navy-950/70 px-3 py-2 text-center">
                    <div className="text-[10px] uppercase text-slate-500">ML Score</div>
                    <div className="font-mono text-base font-semibold text-slate-100">
                      {active.prediction?.risk_score ?? "—"}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-navy-950/70 px-3 py-2 text-center">
                    <div className="text-[10px] uppercase text-slate-500">Graph Score</div>
                    <div className="font-mono text-base font-semibold text-cyan-300">
                      {graph?.graph_risk_score ?? "—"}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-700 bg-navy-800 px-3.5 py-2 text-center">
                    <div className="text-[10px] uppercase text-slate-400">Fused Risk</div>
                    <div className="mt-0.5">
                      <RiskBadge category={active.final_risk_level} score={active.final_risk_score} />
                    </div>
                  </div>
                </div>
              </div>

              {/* 5-Agent pipeline visual */}
              <div className="grid gap-2 sm:grid-cols-5">
                {AGENT_META.map((agent, idx) => {
                  const Icon = agent.icon;
                  const done = completedNodes.has(agent.key);
                  const traceStep = active.trace.find((t) => t.node_name === agent.key);
                  return (
                    <div
                      key={agent.key}
                      className={`rounded-lg border p-2.5 transition ${
                        done
                          ? "border-emerald-500/30 bg-emerald-500/5"
                          : "border-slate-800 bg-navy-950/40"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-[10px] text-slate-500">Agent {idx + 1}</span>
                        {done ? (
                          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                        ) : (
                          <Clock className="h-3.5 w-3.5 text-slate-600" />
                        )}
                      </div>
                      <div className="mt-1.5 flex items-center gap-1.5">
                        <Icon className={`h-3.5 w-3.5 shrink-0 ${done ? "text-sky-300" : "text-slate-500"}`} />
                        <span className="truncate text-[11px] font-medium text-slate-200">
                          {agent.title}
                        </span>
                      </div>
                      {traceStep && (
                        <div className="mt-1 font-mono text-[10px] text-slate-500">
                          {traceStep.duration_ms.toFixed(1)} ms
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Supporting vs Contradicting Evidence */}
            {risk && (
              <div className="grid gap-4 md:grid-cols-2">
                <div className="panel-card rounded-xl p-4">
                  <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-rose-300">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Supporting Evidence ({risk.supporting_evidence.length})
                  </div>
                  <ul className="space-y-1.5 text-xs text-slate-300">
                    {risk.supporting_evidence.map((s, i) => (
                      <li key={i} className="flex items-start gap-2">
                        <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-rose-400" />
                        <span>{s}</span>
                      </li>
                    ))}
                    {!risk.supporting_evidence.length && <li className="text-slate-500">None flagged.</li>}
                  </ul>
                </div>
                <div className="panel-card rounded-xl p-4">
                  <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-300">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    Contradicting / Mitigating ({risk.contradicting_evidence.length})
                  </div>
                  <ul className="space-y-1.5 text-xs text-slate-300">
                    {risk.contradicting_evidence.map((s, i) => (
                      <li key={i} className="flex items-start gap-2">
                        <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
                        <span>{s}</span>
                      </li>
                    ))}
                    {!risk.contradicting_evidence.length && <li className="text-slate-500">None recorded.</li>}
                  </ul>
                </div>
              </div>
            )}

            {/* Tabs */}
            <div className="panel-card rounded-xl overflow-hidden">
              <div className="flex flex-wrap border-b border-slate-800 bg-navy-900/60 px-2">
                {[
                  { id: "report", label: "Final Report" },
                  { id: "agents", label: "Agent Outputs" },
                  { id: "rag", label: `RAG Citations (${rag?.passages?.length || 0})` },
                  { id: "graph", label: `Graph Findings (${graph?.signals?.length || 0})` },
                  { id: "trace", label: `Execution Trace (${active.trace.length})` },
                ].map((t) => (
                  <button
                    key={t.id}
                    onClick={() => setTab(t.id as any)}
                    className={`border-b-2 px-4 py-3 text-xs font-medium transition ${
                      tab === t.id
                        ? "border-sky-400 text-sky-300"
                        : "border-transparent text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              <div className="p-5">
                {tab === "report" && <MarkdownView content={active.final_report_md} />}

                {tab === "agents" && (
                  <div className="space-y-3">
                    {active.findings.map((f, idx) => (
                      <div key={idx} className="rounded-lg border border-slate-800 bg-navy-950/60 p-4">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-semibold text-white">{f.agent_name}</span>
                          <span className="rounded-full border border-slate-700 bg-navy-800 px-2 py-0.5 font-mono text-[10px] uppercase text-slate-300">
                            {f.severity}
                          </span>
                        </div>
                        <p className="mt-2 text-xs leading-relaxed text-slate-300">{f.summary}</p>
                      </div>
                    ))}
                  </div>
                )}

                {tab === "rag" && (
                  <div className="space-y-3">
                    <div className="rounded-lg border border-slate-800 bg-navy-950/50 p-3 text-xs text-slate-400">
                      <span className="font-semibold text-slate-200">Query:</span> {rag?.query}{" "}
                      <span className="ml-2 font-mono text-[10px] text-sky-400">
                        ({rag?.vector_store} · {rag?.latency_ms} ms)
                      </span>
                    </div>
                    {(rag?.passages || []).map((p) => (
                      <div key={p.chunk_id} className="rounded-lg border border-slate-800 bg-navy-950/70 p-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-sky-300">{p.citation}</span>
                          <span className="rounded-full bg-sky-500/15 px-2 py-0.5 font-mono text-[10px] text-sky-300">
                            sim {p.score.toFixed(3)}
                          </span>
                        </div>
                        <p className="mt-2 text-xs leading-relaxed text-slate-300">{p.text}</p>
                      </div>
                    ))}
                  </div>
                )}

                {tab === "graph" && (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/25 bg-amber-500/10 p-3 text-xs text-amber-200">
                      <span>{graph?.caveat || "Shared devices or IPs are investigative signals, not proof of fraud."}</span>
                      <button
                        onClick={() => onExploreGraph(active.transaction_id)}
                        className="rounded-md bg-amber-400/20 px-2.5 py-1 text-[11px] font-medium text-amber-100 hover:bg-amber-400/30"
                      >
                        Open in Graph Explorer
                      </button>
                    </div>
                    <div className="grid gap-3 md:grid-cols-3 text-xs">
                      {[
                        { label: "Device Analysis", data: graph?.device_analysis },
                        { label: "IP Analysis", data: graph?.ip_analysis },
                        { label: "Merchant Analysis", data: graph?.merchant_analysis },
                      ].map((box) => (
                        <div key={box.label} className="rounded-lg border border-slate-800 bg-navy-950/70 p-3.5">
                          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                            {box.label}
                          </div>
                          <div className="mt-2 space-y-1 font-mono text-[11px] text-slate-200">
                            <div>Accounts: {box.data?.linked_customer_count ?? 0}</div>
                            <div>Tx Count: {box.data?.transaction_count ?? 0}</div>
                            <div>Flagged: {box.data?.flagged_count ?? 0}</div>
                            <div>Avg Risk: {box.data?.avg_risk_score ?? 0}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                    {(graph?.cypher_queries_executed || []).map((q, i) => (
                      <pre
                        key={i}
                        className="overflow-x-auto rounded-lg border border-slate-800 bg-navy-950 p-3 font-mono text-[11px] text-sky-200/90"
                      >
                        {q}
                      </pre>
                    ))}
                  </div>
                )}

                {tab === "trace" && (
                  <div className="space-y-3">
                    {active.trace.map((t) => (
                      <div
                        key={t.step}
                        className="flex gap-3 rounded-lg border border-slate-800 bg-navy-950/60 p-3.5"
                      >
                        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-sky-500/30 bg-sky-500/10 font-mono text-xs text-sky-300">
                          {t.step}
                        </div>
                        <div className="min-w-0 flex-1 text-xs">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-semibold text-white">{t.agent_title}</span>
                            <span className="inline-flex items-center gap-2 font-mono text-[10px] text-slate-400">
                              <span className="text-emerald-300">{t.status}</span> · attempt {t.attempt} · {t.duration_ms.toFixed(1)} ms
                            </span>
                          </div>
                          <div className="mt-1 text-slate-400">
                            <span className="text-slate-500">In:</span> {t.input_summary}
                          </div>
                          <div className="mt-0.5 text-slate-200">
                            <span className="text-slate-500">Out:</span> {t.output_summary}
                          </div>
                          {t.error && (
                            <div className="mt-1 text-rose-300">Error: {t.error}</div>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Human Review Checkpoint */}
            <div className="panel-card rounded-xl p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <GitBranch className="h-4 w-4 text-sky-400" />
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-white">
                    Human Review Checkpoint (Required Before Action)
                  </h4>
                </div>
                {active.human_review_decision && (
                  <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
                    Recorded: {active.human_review_decision.replace(/_/g, " ")} by {active.human_reviewer}
                  </span>
                )}
              </div>
              <textarea
                rows={2}
                value={reviewNotes}
                onChange={(e) => setReviewNotes(e.target.value)}
                placeholder="Analyst rationale (stored in immutable audit log)..."
                className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-slate-200 placeholder-slate-500 focus:border-sky-500/60 focus:outline-none"
              />
              <div className="flex flex-wrap gap-2">
                {[
                  { id: "approved_legitimate", label: "Approve as Legitimate", cls: "border-emerald-500/35 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20", icon: CheckCircle2 },
                  { id: "requested_step_up", label: "Recommend Step-Up MFA", cls: "border-amber-500/35 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20", icon: ShieldCheck },
                  { id: "escalated_to_l2", label: "Escalate to L2 Specialist", cls: "border-rose-500/35 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20", icon: AlertTriangle },
                  { id: "dismissed", label: "Dismiss Alert", cls: "border-slate-700 bg-navy-800 text-slate-300 hover:bg-slate-700", icon: XCircle },
                ].map((btn) => {
                  const Icon = btn.icon;
                  return (
                    <button
                      key={btn.id}
                      disabled={reviewBusy}
                      onClick={() => handleReview(btn.id)}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition disabled:opacity-50 ${btn.cls}`}
                    >
                      <Icon className="h-3.5 w-3.5" /> {btn.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
