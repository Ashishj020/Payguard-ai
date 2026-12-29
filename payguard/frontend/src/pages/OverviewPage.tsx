import React from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  DollarSign,
  Eye,
  ShieldAlert,
  TrendingUp,
  Activity,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { DashboardSummary, TransactionRecord } from "../types";
import { formatCurrency, formatTime, RISK_COLORS, RiskBadge, ScoreBar } from "../components/RiskBadge";

interface OverviewPageProps {
  summary: DashboardSummary | null;
  loading: boolean;
  onSelectTx: (tx: TransactionRecord) => void;
  onInvestigateTx: (txId: string) => void;
  onNavigate: (page: string) => void;
}

export function OverviewPage({
  summary,
  loading,
  onSelectTx,
  onInvestigateTx,
  onNavigate,
}: OverviewPageProps) {
  if (loading || !summary) {
    return (
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {Array.from({ length: 6 }).map((_, i) => (
          <div key={i} className="panel-card h-28 animate-pulse rounded-xl p-5" />
        ))}
      </div>
    );
  }

  const { kpis, risk_distribution, volume_timeline, recent_suspicious } = summary;

  const statCards = [
    {
      label: "Transactions Processed",
      value: kpis.transactions_processed.toLocaleString(),
      sub: "Scored via XGBoost v1.0.0",
      icon: Activity,
      accent: "text-sky-400 bg-sky-500/10 border-sky-500/20",
    },
    {
      label: "Transactions Flagged",
      value: kpis.transactions_flagged.toLocaleString(),
      sub: `${kpis.fraud_rate.toFixed(2)}% flagged rate`,
      icon: ShieldAlert,
      accent: "text-rose-400 bg-rose-500/10 border-rose-500/20",
    },
    {
      label: "High / Critical Risk",
      value: kpis.high_risk_transactions.toLocaleString(),
      sub: "Risk score ≥ 60 / 100",
      icon: AlertTriangle,
      accent: "text-orange-400 bg-orange-500/10 border-orange-500/20",
    },
    {
      label: "Flagged Rate",
      value: `${kpis.fraud_rate.toFixed(2)}%`,
      sub: "Threshold-calibrated ML",
      icon: TrendingUp,
      accent: "text-amber-400 bg-amber-500/10 border-amber-500/20",
    },
    {
      label: "Avg Transaction Value",
      value: formatCurrency(kpis.avg_transaction_value),
      sub: "Across monitored window",
      icon: DollarSign,
      accent: "text-emerald-400 bg-emerald-500/10 border-emerald-500/20",
    },
    {
      label: "Pending Human Reviews",
      value: kpis.pending_human_reviews.toLocaleString(),
      sub: `${kpis.investigations_total} total investigations`,
      icon: Eye,
      accent: "text-cyan-300 bg-cyan-500/10 border-cyan-500/20",
    },
  ];

  return (
    <div className="space-y-6">
      {/* KPI strip */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {statCards.map((c) => {
          const Icon = c.icon;
          return (
            <div
              key={c.label}
              className="panel-card group rounded-xl p-5 transition hover:border-slate-600/60"
            >
              <div className="flex items-start justify-between">
                <div>
                  <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
                    {c.label}
                  </p>
                  <p className="mt-2 text-2xl font-semibold tracking-tight text-white tabular-nums">
                    {c.value}
                  </p>
                  <p className="mt-1 text-xs text-slate-500">{c.sub}</p>
                </div>
                <div className={`rounded-lg border p-2.5 ${c.accent}`}>
                  <Icon className="h-4 w-4" />
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Charts row */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="panel-card rounded-xl p-5 lg:col-span-8">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-white">Transaction Volume & Flagged Trend</h3>
              <p className="text-xs text-slate-400">Daily scored transactions vs. ML-flagged anomalies</p>
            </div>
            <div className="flex items-center gap-4 text-[11px] text-slate-400">
              <span className="flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-sky-400" /> Total
              </span>
              <span className="flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-rose-400" /> Flagged
              </span>
            </div>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={volume_timeline}>
                <defs>
                  <linearGradient id="totalGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#38BDF8" stopOpacity={0.32} />
                    <stop offset="95%" stopColor="#38BDF8" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="flagGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#F43F5E" stopOpacity={0.42} />
                    <stop offset="95%" stopColor="#F43F5E" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" />
                <XAxis
                  dataKey="date"
                  tick={{ fill: "#64748b", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                  tickFormatter={(v) => v.slice(5)}
                />
                <YAxis tick={{ fill: "#64748b", fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0c1426",
                    borderColor: "rgba(148,163,184,0.2)",
                    borderRadius: 10,
                    fontSize: 12,
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="total"
                  name="Total Tx"
                  stroke="#38BDF8"
                  strokeWidth={2}
                  fill="url(#totalGrad)"
                />
                <Area
                  type="monotone"
                  dataKey="flagged"
                  name="Flagged"
                  stroke="#F43F5E"
                  strokeWidth={2}
                  fill="url(#flagGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card rounded-xl p-5 lg:col-span-4">
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-white">Risk Distribution</h3>
            <p className="text-xs text-slate-400">Calibrated 0–100 score buckets</p>
          </div>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={risk_distribution} layout="vertical" margin={{ left: 8, right: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.06)" horizontal={false} />
                <XAxis type="number" tick={{ fill: "#64748b", fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis
                  type="category"
                  dataKey="category"
                  tick={{ fill: "#cbd5e1", fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  width={62}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0c1426",
                    borderColor: "rgba(148,163,184,0.2)",
                    borderRadius: 10,
                    fontSize: 12,
                  }}
                />
                <Bar dataKey="count" radius={[0, 6, 6, 0]} barSize={22}>
                  {risk_distribution.map((entry) => (
                    <Cell key={entry.category} fill={RISK_COLORS[entry.category]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-emerald-500/20 bg-emerald-500/5 px-3 py-2 text-[11px] text-emerald-300">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
            <span>Human-in-the-loop enforced: no automated account blocks.</span>
          </div>
        </div>
      </div>

      {/* Recent suspicious table */}
      <div className="panel-card overflow-hidden rounded-xl">
        <div className="flex items-center justify-between border-b border-slate-800/80 px-5 py-4">
          <div>
            <h3 className="text-sm font-semibold text-white">Recent Suspicious Activity</h3>
            <p className="text-xs text-slate-400">
              Latest elevated-risk events (score ≥ 55). Click any row to inspect SHAP or launch LangGraph investigation.
            </p>
          </div>
          <button
            onClick={() => onNavigate("transactions")}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-navy-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-sky-500/50 hover:text-sky-300"
          >
            View All <ArrowUpRight className="h-3.5 w-3.5" />
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800/80 text-[11px] uppercase tracking-wider text-slate-500">
                <th className="px-5 py-3">Transaction</th>
                <th className="px-4 py-3">Customer</th>
                <th className="px-4 py-3">Merchant</th>
                <th className="px-4 py-3">Amount</th>
                <th className="px-4 py-3">Risk Score</th>
                <th className="px-4 py-3">Category</th>
                <th className="px-4 py-3">Time</th>
                <th className="px-5 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {recent_suspicious.map((tx) => (
                <tr
                  key={tx.transaction_id}
                  onClick={() => onSelectTx(tx)}
                  className="cursor-pointer transition hover:bg-navy-800/70"
                >
                  <td className="px-5 py-3 font-mono text-sky-300">{tx.transaction_id}</td>
                  <td className="px-4 py-3 font-mono text-slate-300">{tx.customer_id}</td>
                  <td className="px-4 py-3">
                    <div className="max-w-[180px] truncate text-slate-200">{tx.merchant_name}</div>
                    <div className="text-[10px] capitalize text-slate-500">
                      {tx.merchant_category.replace("_", " ")}
                    </div>
                  </td>
                  <td className="px-4 py-3 font-mono font-medium text-white tabular-nums">
                    {formatCurrency(tx.amount)}
                  </td>
                  <td className="px-4 py-3">
                    <ScoreBar score={tx.risk_score} />
                  </td>
                  <td className="px-4 py-3">
                    <RiskBadge category={tx.risk_category} />
                  </td>
                  <td className="px-4 py-3 text-slate-400">{formatTime(tx.timestamp)}</td>
                  <td className="px-5 py-3 text-right">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onInvestigateTx(tx.transaction_id);
                      }}
                      className="rounded-md border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 text-[11px] font-medium text-sky-300 transition hover:bg-sky-500/20"
                    >
                      Investigate
                    </button>
                  </td>
                </tr>
              ))}
              {!recent_suspicious.length && (
                <tr>
                  <td colSpan={8} className="px-5 py-8 text-center text-slate-500">
                    No suspicious transactions in current window.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
