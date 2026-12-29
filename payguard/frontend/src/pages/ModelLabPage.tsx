import React, { useEffect, useMemo, useState } from "react";
import { Award, Cpu, SlidersHorizontal, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Legend,
} from "recharts";
import { api } from "../services/api";
import type { EvaluationReport } from "../types";

const MODEL_COLORS: Record<string, string> = {
  xgboost: "#38BDF8",
  random_forest: "#10B981",
  pytorch_nn: "#F59E0B",
  logistic_regression: "#A78BFA",
};

export function ModelLabPage() {
  const [report, setReport] = useState<EvaluationReport | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>("xgboost");
  const [thrIdx, setThrIdx] = useState<number>(15); // corresponds to 0.80

  useEffect(() => {
    api.modelsEvaluation().then((data) => {
      setReport(data);
      const best = data.best_model_by_pr_auc || "xgboost";
      setSelectedModel(best);
      const sweep = data.models[best]?.threshold_sweep || [];
      const opt = data.models[best]?.optimal_threshold ?? 0.5;
      const closest = sweep.reduce(
        (bestI, item, i) =>
          Math.abs(item.threshold - opt) < Math.abs(sweep[bestI].threshold - opt) ? i : bestI,
        0
      );
      setThrIdx(closest);
    });
  }, []);

  const modelKeys = useMemo(() => (report ? Object.keys(report.models) : []), [report]);
  const active = report?.models[selectedModel];
  const sweepPoint = active?.threshold_sweep?.[thrIdx] || active?.threshold_sweep?.[9];
  const shapSummary = report?.shap_summaries?.[selectedModel];

  // Merge curves for Recharts overlays
  const rocSeries = useMemo(() => {
    if (!report) return [];
    const grid = Array.from({ length: 41 }, (_, i) => Number((i / 40).toFixed(3)));
    const interp = (pts: Array<{ x: number; y: number }>, targetX: number) => {
      for (let i = 1; i < pts.length; i++) {
        if (pts[i].x >= targetX) {
          const prev = pts[i - 1];
          const curr = pts[i];
          const span = curr.x - prev.x || 1e-9;
          return Number((prev.y + ((targetX - prev.x) / span) * (curr.y - prev.y)).toFixed(4));
        }
      }
      return pts[pts.length - 1]?.y ?? 1;
    };
    return grid.map((x) => {
      const row: Record<string, number> = { fpr: x, baseline: x };
      for (const k of Object.keys(report.models)) {
        row[k] = interp(report.models[k].roc_curve, x);
      }
      return row;
    });
  }, [report]);

  const prSeries = useMemo(() => {
    if (!report) return [];
    const grid = Array.from({ length: 41 }, (_, i) => Number((i / 40).toFixed(3)));
    const interp = (pts: Array<{ x: number; y: number }>, targetX: number) => {
      const sorted = [...pts].sort((a, b) => a.x - b.x);
      for (let i = 1; i < sorted.length; i++) {
        if (sorted[i].x >= targetX) {
          const prev = sorted[i - 1];
          const curr = sorted[i];
          const span = curr.x - prev.x || 1e-9;
          return Number((prev.y + ((targetX - prev.x) / span) * (curr.y - prev.y)).toFixed(4));
        }
      }
      return sorted[sorted.length - 1]?.y ?? 0;
    };
    return grid.map((r) => {
      const row: Record<string, number> = { recall: r };
      for (const k of Object.keys(report.models)) {
        row[k] = interp(report.models[k].pr_curve, r);
      }
      return row;
    });
  }, [report]);

  if (!report || !active) {
    return <div className="panel-card h-64 animate-pulse rounded-xl p-6" />;
  }

  return (
    <div className="space-y-6">
      {/* Header banner */}
      <div className="panel-card flex flex-wrap items-center justify-between gap-4 rounded-xl p-5">
        <div>
          <div className="flex items-center gap-2 text-xs text-sky-400">
            <Cpu className="h-4 w-4" />
            <span className="font-mono uppercase tracking-wider">
              {report.split_strategy} · seed={report.seed} · {report.version}
            </span>
          </div>
          <h2 className="mt-1 text-lg font-semibold text-white">Model Laboratory &amp; Explainability</h2>
          <p className="text-xs text-slate-400">
            Real metrics on {report.split_sizes.test.toLocaleString()} held-out chronological synthetic transactions
            ({report.split_sizes.train.toLocaleString()} train / {report.split_sizes.validation.toLocaleString()} val).
          </p>
        </div>
        <div className="flex items-center gap-2 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3.5 py-2 text-xs text-sky-200">
          <Award className="h-4 w-4 text-sky-400" />
          <span>
            Best PR-AUC:{" "}
            <strong className="text-white">{report.models[report.best_model_by_pr_auc]?.display_name}</strong> (
            {report.models[report.best_model_by_pr_auc]?.metrics_optimal_threshold.pr_auc.toFixed(4)})
          </span>
        </div>
      </div>

      {/* Model comparison table */}
      <div className="panel-card overflow-hidden rounded-xl">
        <div className="border-b border-slate-800 px-5 py-3.5">
          <h3 className="text-sm font-semibold text-white">All Trained Models — Test Set Comparison</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-500">
                <th className="px-5 py-3">Model</th>
                <th className="px-4 py-3">PR-AUC</th>
                <th className="px-4 py-3">ROC-AUC</th>
                <th className="px-4 py-3">F1</th>
                <th className="px-4 py-3">Precision</th>
                <th className="px-4 py-3">Recall</th>
                <th className="px-4 py-3">FPR / FNR</th>
                <th className="px-4 py-3">Opt Thr</th>
                <th className="px-5 py-3 text-right">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {modelKeys.map((k) => {
                const item = report.models[k];
                const m = item.metrics_optimal_threshold;
                const isSelected = k === selectedModel;
                const isBest = k === report.best_model_by_pr_auc;
                return (
                  <tr
                    key={k}
                    onClick={() => setSelectedModel(k)}
                    className={`cursor-pointer transition ${
                      isSelected ? "bg-sky-500/10" : "hover:bg-navy-800/60"
                    }`}
                  >
                    <td className="px-5 py-3">
                      <div className="flex items-center gap-2">
                        <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: MODEL_COLORS[k] }} />
                        <span className="font-semibold text-white">{item.display_name}</span>
                        {isBest && (
                          <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-sky-300">
                            BEST
                          </span>
                        )}
                      </div>
                      <div className="pl-4 text-[10px] text-slate-500">{item.framework}</div>
                    </td>
                    <td className="px-4 py-3 font-mono font-semibold text-sky-300">{m.pr_auc.toFixed(4)}</td>
                    <td className="px-4 py-3 font-mono text-slate-200">{m.roc_auc.toFixed(4)}</td>
                    <td className="px-4 py-3 font-mono text-emerald-300">{m.f1.toFixed(4)}</td>
                    <td className="px-4 py-3 font-mono text-slate-200">{m.precision.toFixed(4)}</td>
                    <td className="px-4 py-3 font-mono text-slate-200">{m.recall.toFixed(4)}</td>
                    <td className="px-4 py-3 font-mono text-[11px] text-slate-400">
                      {(m.fpr * 100).toFixed(2)}% / {(m.fnr * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-300">{item.optimal_threshold.toFixed(2)}</td>
                    <td className="px-5 py-3 text-right font-mono text-slate-300">
                      {item.inference_latency_ms.toFixed(4)} ms/tx
                    </td>
                  </tr>
                );
              })}
              {/* SMOTE ablation row */}
              {report.smote_ablation && (
                <tr className="bg-navy-950/50 text-slate-400">
                  <td className="px-5 py-2.5 text-[11px] italic">
                    Logistic Regression + SMOTE (ablation)
                  </td>
                  <td className="px-4 py-2.5 font-mono">{Number(report.smote_ablation.pr_auc).toFixed(4)}</td>
                  <td className="px-4 py-2.5 font-mono">{Number(report.smote_ablation.roc_auc).toFixed(4)}</td>
                  <td className="px-4 py-2.5 font-mono">{Number(report.smote_ablation.f1).toFixed(4)}</td>
                  <td className="px-4 py-2.5 font-mono">{Number(report.smote_ablation.precision).toFixed(4)}</td>
                  <td className="px-4 py-2.5 font-mono">{Number(report.smote_ablation.recall).toFixed(4)}</td>
                  <td colSpan={3} className="px-5 py-2.5 text-right text-[10px] text-slate-500">
                    Fixed thr=0.50 · sampling={report.smote_ablation.sampling_strategy}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* ROC + PR curves */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="panel-card rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white">ROC Curves (All 4 Models)</h3>
          <p className="mb-3 text-xs text-slate-400">True Positive Rate vs. False Positive Rate</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocSeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" />
                <XAxis dataKey="fpr" tick={{ fill: "#64748b", fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: "#64748b", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="baseline" name="Random" stroke="#475569" strokeDasharray="4 4" dot={false} />
                {modelKeys.map((k) => (
                  <Line
                    key={k}
                    type="monotone"
                    dataKey={k}
                    name={report.models[k].display_name}
                    stroke={MODEL_COLORS[k]}
                    strokeWidth={k === selectedModel ? 2.5 : 1.5}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white">Precision–Recall Curves</h3>
          <p className="mb-3 text-xs text-slate-400">Primary imbalanced fraud detection evaluation curve</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={prSeries}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" />
                <XAxis dataKey="recall" tick={{ fill: "#64748b", fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: "#64748b", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {modelKeys.map((k) => (
                  <Line
                    key={k}
                    type="monotone"
                    dataKey={k}
                    name={report.models[k].display_name}
                    stroke={MODEL_COLORS[k]}
                    strokeWidth={k === selectedModel ? 2.5 : 1.5}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Interactive Threshold Tuning + Confusion Matrix */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="panel-card rounded-xl p-5 lg:col-span-7 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
                <SlidersHorizontal className="h-4 w-4 text-sky-400" />
                Decision Threshold Tuning — {active.display_name}
              </h3>
              <p className="text-xs text-slate-400">Explore live Precision / Recall / FPR tradeoffs on the test sweep.</p>
            </div>
            <div className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1 font-mono text-sm font-semibold text-sky-300">
              θ = {sweepPoint?.threshold.toFixed(2)}
            </div>
          </div>

          <input
            type="range"
            min={0}
            max={Math.max(0, active.threshold_sweep.length - 1)}
            value={thrIdx}
            onChange={(e) => setThrIdx(Number(e.target.value))}
            className="w-full accent-sky-400"
          />

          <div className="h-48">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={active.threshold_sweep}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" />
                <XAxis dataKey="threshold" tick={{ fill: "#64748b", fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: "#64748b", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="precision" name="Precision" stroke="#38BDF8" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="recall" name="Recall" stroke="#10B981" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="f1" name="F1 Score" stroke="#F59E0B" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card rounded-xl p-5 lg:col-span-5 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-white">Confusion Matrix @ θ = {sweepPoint?.threshold.toFixed(2)}</h3>
            <p className="text-xs text-slate-400">
              F1 {(sweepPoint?.f1 ?? 0).toFixed(4)} · P {(sweepPoint?.precision ?? 0).toFixed(4)} · R{" "}
              {(sweepPoint?.recall ?? 0).toFixed(4)}
            </p>
          </div>
          <div className="grid grid-cols-2 gap-3 text-center">
            <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/10 p-4">
              <div className="text-[10px] uppercase tracking-wider text-emerald-300">True Negative (TN)</div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">{sweepPoint?.tn ?? 0}</div>
              <div className="text-[10px] text-slate-400">Legit cleared</div>
            </div>
            <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-4">
              <div className="text-[10px] uppercase tracking-wider text-amber-300">False Positive (FP)</div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">{sweepPoint?.fp ?? 0}</div>
              <div className="text-[10px] text-slate-400">FPR {((sweepPoint?.fpr ?? 0) * 100).toFixed(2)}%</div>
            </div>
            <div className="rounded-xl border border-rose-500/25 bg-rose-500/10 p-4">
              <div className="text-[10px] uppercase tracking-wider text-rose-300">False Negative (FN)</div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">{sweepPoint?.fn ?? 0}</div>
              <div className="text-[10px] text-slate-400">FNR {((sweepPoint?.fnr ?? 0) * 100).toFixed(1)}%</div>
            </div>
            <div className="rounded-xl border border-sky-500/30 bg-sky-500/15 p-4">
              <div className="text-[10px] uppercase tracking-wider text-sky-300">True Positive (TP)</div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">{sweepPoint?.tp ?? 0}</div>
              <div className="text-[10px] text-slate-400">Fraud caught</div>
            </div>
          </div>
        </div>
      </div>

      {/* Global Feature Importance + SHAP Beeswarm Summary */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="panel-card rounded-xl p-5">
          <div className="mb-3 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-sky-400" />
            <div>
              <h3 className="text-sm font-semibold text-white">Global Mean |SHAP| Importance</h3>
              <p className="text-xs text-slate-400">
                {active.display_name} ({shapSummary?.n_samples ?? 0} test samples)
              </p>
            </div>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={(shapSummary?.global_importance || []).slice(0, 10)}
                layout="vertical"
                margin={{ left: 10, right: 16 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.06)" horizontal={false} />
                <XAxis type="number" tick={{ fill: "#64748b", fontSize: 10 }} />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={150}
                  tick={{ fill: "#cbd5e1", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill={MODEL_COLORS[selectedModel]} radius={[0, 5, 5, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card rounded-xl p-5">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-white">SHAP Summary Plot (Beeswarm)</h3>
              <p className="text-xs text-slate-400">Dot color: blue = low feature value, rose = high feature value</p>
            </div>
          </div>
          <div className="space-y-2.5 pt-1">
            {(shapSummary?.beeswarm || []).slice(0, 8).map((row) => {
              const maxS = Math.max(
                ...((shapSummary?.beeswarm || []).flatMap((b) => b.points.map((p) => Math.abs(p.shap)))),
                0.5
              );
              return (
                <div key={row.feature} className="grid grid-cols-12 items-center gap-2 text-[11px]">
                  <div className="col-span-4 truncate text-slate-300" title={row.label}>
                    {row.label}
                  </div>
                  <div className="relative col-span-8 h-5 rounded bg-navy-950/70">
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-700" />
                    {row.points.map((pt, i) => {
                      const leftPct = 50 + (pt.shap / maxS) * 45;
                      const jitter = ((i * 37) % 10 - 5) * 1.1;
                      const color =
                        pt.feature_norm > 0.65
                          ? "#F43F5E"
                          : pt.feature_norm > 0.35
                          ? "#A78BFA"
                          : "#38BDF8";
                      return (
                        <span
                          key={i}
                          title={`SHAP=${pt.shap.toFixed(3)}, norm_val=${pt.feature_norm}`}
                          style={{
                            left: `${Math.max(3, Math.min(97, leftPct))}%`,
                            top: `calc(50% + ${jitter}px - 3px)`,
                            backgroundColor: color,
                          }}
                          className="absolute h-1.5 w-1.5 rounded-full opacity-80"
                        />
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* PyTorch Training Curve */}
      {report.training_curves?.pytorch_nn?.length ? (
        <div className="panel-card rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white">PyTorch Neural Network — Learning Curve</h3>
          <p className="mb-3 text-xs text-slate-400">Training BCEWithLogitsLoss vs. Validation PR-AUC across epochs</p>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={report.training_curves.pytorch_nn}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" />
                <XAxis dataKey="epoch" tick={{ fill: "#64748b", fontSize: 11 }} />
                <YAxis yAxisId="left" tick={{ fill: "#64748b", fontSize: 11 }} />
                <YAxis yAxisId="right" orientation="right" domain={[0.7, 1]} tick={{ fill: "#64748b", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line yAxisId="left" type="monotone" dataKey="train_loss" name="Train Loss" stroke="#FB923C" strokeWidth={2} dot={false} />
                <Line yAxisId="right" type="monotone" dataKey="val_pr_auc" name="Val PR-AUC" stroke="#38BDF8" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      ) : null}
    </div>
  );
}
