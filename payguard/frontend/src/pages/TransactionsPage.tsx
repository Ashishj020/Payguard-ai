import React, { useEffect, useState } from "react";
import {
  Bot,
  ChevronLeft,
  ChevronRight,
  Plus,
  Search,
  Sparkles,
  X,
  ArrowUpDown,
} from "lucide-react";
import { api } from "../services/api";
import type { TransactionRecord } from "../types";
import { formatCurrency, formatTime, RiskBadge, ScoreBar } from "../components/RiskBadge";
import { ShapWaterfallChart } from "../components/ShapChart";

interface TransactionsPageProps {
  selectedTxId?: string | null;
  onClearSelected?: () => void;
  onInvestigate: (txId: string) => void;
  onViewGraph: (entityId: string) => void;
  refreshToken?: number;
}

export function TransactionsPage({
  selectedTxId,
  onClearSelected,
  onInvestigate,
  onViewGraph,
  refreshToken = 0,
}: TransactionsPageProps) {
  const [items, setItems] = useState<TransactionRecord[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");
  const [catFilter, setCatFilter] = useState("All");
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const [sortBy, setSortBy] = useState("risk_score");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [loading, setLoading] = useState(true);

  const [detail, setDetail] = useState<TransactionRecord | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [showPredictModal, setShowPredictModal] = useState(false);
  const [predictBusy, setPredictBusy] = useState(false);
  const [predictForm, setPredictForm] = useState({
    customer_id: "CUST_0042",
    merchant_category: "crypto",
    merchant_name: "Nova Crypto Exchange",
    amount: 1850,
    is_online: 1,
    device_consistency: 0,
    geo_distance_km: 1450,
    tx_frequency_24h: 7,
    time_since_prev_tx_min: 2.5,
    customer_avg_amount: 110,
    ip_account_count_prior: 4,
    device_account_count_prior: 3,
    device_id: "DEV_RING_002",
    ip_address: "198.51.100.24",
    model_name: "xgboost",
  });

  const loadList = async () => {
    setLoading(true);
    try {
      const res = await api.listTransactions({
        search: search || undefined,
        risk_category: riskFilter !== "All" ? riskFilter : undefined,
        merchant_category: catFilter !== "All" ? catFilter : undefined,
        flagged_only: flaggedOnly,
        sort_by: sortBy,
        sort_dir: sortDir,
        page,
        page_size: 20,
      });
      setItems(res.items);
      setTotal(res.total);
      setTotalPages(res.total_pages);
      setCategories(res.available_categories);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadList();
  }, [page, riskFilter, catFilter, flaggedOnly, sortBy, sortDir, refreshToken]);

  useEffect(() => {
    const t = window.setTimeout(() => {
      setPage(1);
      loadList();
    }, 280);
    return () => window.clearTimeout(t);
  }, [search]);

  const openDetail = async (id: string) => {
    setDetailLoading(true);
    try {
      const full = await api.getTransaction(id);
      setDetail(full);
    } finally {
      setDetailLoading(false);
    }
  };

  useEffect(() => {
    if (selectedTxId) {
      openDetail(selectedTxId);
    }
  }, [selectedTxId]);

  const toggleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
  };

  const handlePredictSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setPredictBusy(true);
    try {
      const res = await api.predictTransaction({
        ...predictForm,
        amount: Number(predictForm.amount),
        geo_distance_km: Number(predictForm.geo_distance_km),
        tx_frequency_24h: Number(predictForm.tx_frequency_24h),
        time_since_prev_tx_min: Number(predictForm.time_since_prev_tx_min),
        customer_avg_amount: Number(predictForm.customer_avg_amount),
        ip_account_count_prior: Number(predictForm.ip_account_count_prior),
        device_account_count_prior: Number(predictForm.device_account_count_prior),
        persist: true,
      });
      setShowPredictModal(false);
      await loadList();
      await openDetail(res.transaction.transaction_id);
    } finally {
      setPredictBusy(false);
    }
  };

  return (
    <div className="relative space-y-4">
      {/* Toolbar */}
      <div className="panel-card flex flex-wrap items-center justify-between gap-3 rounded-xl p-4">
        <div className="flex flex-1 flex-wrap items-center gap-2.5">
          <div className="relative min-w-[230px] flex-1 max-w-sm">
            <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search ID, customer, merchant, device, IP..."
              className="w-full rounded-lg border border-slate-700/80 bg-navy-900 py-2 pl-9 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-sky-500/70 focus:outline-none"
            />
          </div>

          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-navy-900 p-0.5">
            {["All", "Critical", "High", "Medium", "Low"].map((r) => (
              <button
                key={r}
                onClick={() => {
                  setRiskFilter(r);
                  setPage(1);
                }}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                  riskFilter === r
                    ? "bg-sky-500/20 text-sky-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {r}
              </button>
            ))}
          </div>

          <select
            value={catFilter}
            onChange={(e) => {
              setCatFilter(e.target.value);
              setPage(1);
            }}
            className="rounded-lg border border-slate-700/80 bg-navy-900 px-2.5 py-1.5 text-xs text-slate-200 focus:border-sky-500/60 focus:outline-none"
          >
            <option value="All">All Categories</option>
            {categories.map((c) => (
              <option key={c} value={c}>
                {c.replace("_", " ")}
              </option>
            ))}
          </select>

          <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={flaggedOnly}
              onChange={(e) => {
                setFlaggedOnly(e.target.checked);
                setPage(1);
              }}
              className="rounded border-slate-600 bg-navy-900 text-sky-500 focus:ring-sky-500/30"
            />
            Flagged only
          </label>
        </div>

        <button
          onClick={() => setShowPredictModal(true)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 py-2 text-xs font-semibold text-navy-950 transition hover:bg-sky-400"
        >
          <Plus className="h-3.5 w-3.5" /> Score Custom Transaction
        </button>
      </div>

      {/* Table */}
      <div className="panel-card overflow-hidden rounded-xl">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800/80 text-[11px] uppercase tracking-wider text-slate-500">
                <th className="px-4 py-3">Transaction</th>
                <th className="px-4 py-3">Customer / Device</th>
                <th className="px-4 py-3">Merchant</th>
                <th className="px-4 py-3 cursor-pointer hover:text-slate-300" onClick={() => toggleSort("amount")}>
                  <span className="inline-flex items-center gap-1">Amount <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-4 py-3 cursor-pointer hover:text-slate-300" onClick={() => toggleSort("fraud_probability")}>
                  <span className="inline-flex items-center gap-1">Prob <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-4 py-3 cursor-pointer hover:text-slate-300" onClick={() => toggleSort("risk_score")}>
                  <span className="inline-flex items-center gap-1">Risk <ArrowUpDown className="h-3 w-3" /></span>
                </th>
                <th className="px-4 py-3">Category</th>
                <th className="px-4 py-3 cursor-pointer hover:text-slate-300" onClick={() => toggleSort("timestamp")}>
                  <span className="inline-flex items-center gap-1">Time <ArrowUpDown className="h-3 w-3" /></span>
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {loading
                ? Array.from({ length: 8 }).map((_, i) => (
                    <tr key={i}>
                      <td colSpan={8} className="px-4 py-3.5">
                        <div className="h-4 w-full animate-pulse rounded bg-slate-800/60" />
                      </td>
                    </tr>
                  ))
                : items.map((tx) => (
                    <tr
                      key={tx.transaction_id}
                      onClick={() => openDetail(tx.transaction_id)}
                      className={`cursor-pointer transition hover:bg-navy-800/70 ${
                        detail?.transaction_id === tx.transaction_id ? "bg-sky-500/10" : ""
                      }`}
                    >
                      <td className="px-4 py-3">
                        <div className="font-mono text-sky-300">{tx.transaction_id}</div>
                        <div className="text-[10px] text-slate-500">
                          {tx.is_online ? "CNP Online" : "Card Present"}
                        </div>
                      </td>
                      <td className="px-4 py-3">
                        <div className="font-mono text-slate-200">{tx.customer_id}</div>
                        <div className="font-mono text-[10px] text-slate-500">{tx.device_id}</div>
                      </td>
                      <td className="px-4 py-3">
                        <div className="max-w-[180px] truncate text-slate-200">{tx.merchant_name}</div>
                        <div className="text-[10px] capitalize text-slate-500">
                          {tx.merchant_category.replace("_", " ")}
                        </div>
                      </td>
                      <td className="px-4 py-3 font-mono font-medium text-white tabular-nums">
                        {formatCurrency(tx.amount)}
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-300 tabular-nums">
                        {tx.fraud_probability !== null ? `${(tx.fraud_probability * 100).toFixed(1)}%` : "—"}
                      </td>
                      <td className="px-4 py-3">
                        <ScoreBar score={tx.risk_score} />
                      </td>
                      <td className="px-4 py-3">
                        <RiskBadge category={tx.risk_category} />
                      </td>
                      <td className="px-4 py-3 text-slate-400">{formatTime(tx.timestamp)}</td>
                    </tr>
                  ))}
            </tbody>
          </table>
        </div>

        <div className="flex items-center justify-between border-t border-slate-800/80 px-4 py-3 text-xs text-slate-400">
          <span>
            Showing {items.length} of <strong className="text-slate-200">{total}</strong> transactions (synthetic dataset)
          </span>
          <div className="flex items-center gap-2">
            <button
              disabled={page <= 1}
              onClick={() => setPage((p) => p - 1)}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2.5 py-1 disabled:opacity-40 hover:border-slate-500"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Prev
            </button>
            <span className="font-mono text-slate-300">
              {page} / {totalPages}
            </span>
            <button
              disabled={page >= totalPages}
              onClick={() => setPage((p) => p + 1)}
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2.5 py-1 disabled:opacity-40 hover:border-slate-500"
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Slide-over Detail Drawer */}
      {(detail || detailLoading) && (
        <div className="fixed inset-0 z-40 flex justify-end bg-black/55 backdrop-blur-[2px]">
          <div className="h-full w-full max-w-xl overflow-y-auto border-l border-slate-700/70 bg-navy-900 p-6 shadow-2xl">
            <div className="flex items-start justify-between border-b border-slate-800 pb-4">
              <div>
                <p className="font-mono text-xs text-sky-400">{detail?.transaction_id || "Loading..."}</p>
                <h3 className="mt-1 text-lg font-semibold text-white">
                  {detail ? `${formatCurrency(detail.amount)} · ${detail.merchant_name}` : "Transaction Details"}
                </h3>
                {detail && (
                  <div className="mt-2 flex flex-wrap items-center gap-2">
                    <RiskBadge category={detail.risk_category} score={detail.risk_score} />
                    <span className="rounded-full border border-slate-700 bg-navy-800 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                      p = {((detail.fraud_probability ?? 0) * 100).toFixed(2)}%
                    </span>
                    <span className="rounded-full border border-slate-700 bg-navy-800 px-2 py-0.5 font-mono text-[10px] text-slate-400">
                      {detail.model_name} {detail.model_version}
                    </span>
                  </div>
                )}
              </div>
              <button
                onClick={() => {
                  setDetail(null);
                  onClearSelected?.();
                }}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {detailLoading && !detail ? (
              <div className="py-12 text-center text-xs text-slate-400">Computing live SHAP explanation...</div>
            ) : (
              detail && (
                <div className="mt-5 space-y-5">
                  <div className="flex flex-wrap gap-2">
                    <button
                      onClick={() => {
                        setDetail(null);
                        onInvestigate(detail.transaction_id);
                      }}
                      className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-sky-500 px-4 py-2.5 text-xs font-semibold text-navy-950 transition hover:bg-sky-400"
                    >
                      <Bot className="h-4 w-4" /> Launch LangGraph Investigation
                    </button>
                    <button
                      onClick={() => {
                        setDetail(null);
                        onViewGraph(detail.transaction_id);
                      }}
                      className="inline-flex items-center justify-center gap-2 rounded-lg border border-slate-700 bg-navy-800 px-4 py-2.5 text-xs font-medium text-slate-200 transition hover:border-sky-500/50"
                    >
                      Explore Graph
                    </button>
                  </div>

                  {/* Telemetry grid */}
                  <div className="grid grid-cols-2 gap-3 text-xs">
                    {[
                      ["Customer ID", detail.customer_id],
                      ["Card", `${detail.card_id} (${detail.card_network})`],
                      ["Device ID", `${detail.device_id} ${detail.device_consistency ? "✓ known" : "⚠ unseen"}`],
                      ["IP Address", `${detail.ip_address} (${detail.ip_account_count_prior} prior accts)`],
                      ["Category", detail.merchant_category.replace("_", " ")],
                      ["Channel", detail.is_online ? "Card-Not-Present (Online)" : "Card Present"],
                      ["24h Velocity", `${detail.tx_frequency_24h} tx`],
                      ["Prev Tx Gap", detail.time_since_prev_tx_min !== null ? `${detail.time_since_prev_tx_min} min` : "Imputed"],
                      ["Geo Distance", detail.geo_distance_km !== null ? `${detail.geo_distance_km} km` : "Imputed"],
                      ["Customer Baseline", `${formatCurrency(detail.customer_avg_amount)} avg`],
                    ].map(([k, v]) => (
                      <div key={k} className="rounded-lg border border-slate-800 bg-navy-950/60 p-2.5">
                        <div className="text-[10px] uppercase tracking-wider text-slate-500">{k}</div>
                        <div className="mt-0.5 truncate font-mono text-slate-200" title={v}>{v}</div>
                      </div>
                    ))}
                  </div>

                  {/* SHAP Waterfall */}
                  <div className="rounded-xl border border-slate-800 bg-navy-950/70 p-4">
                    <div className="mb-3 flex items-center gap-2">
                      <Sparkles className="h-4 w-4 text-sky-400" />
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-white">
                        Local SHAP Explanation (Actual Model Attribution)
                      </h4>
                    </div>
                    <ShapWaterfallChart explanation={detail.shap_explanation} />
                  </div>
                </div>
              )
            )}
          </div>
        </div>
      )}

      {/* Score custom transaction modal */}
      {showPredictModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm">
          <form
            onSubmit={handlePredictSubmit}
            className="panel-card w-full max-w-lg rounded-2xl p-6 space-y-4"
          >
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div>
                <h3 className="text-base font-semibold text-white">Real-Time Fraud Inference</h3>
                <p className="text-xs text-slate-400">
                  Submit a synthetic transaction payload to score, compute SHAP, update graph & broadcast via WebSocket.
                </p>
              </div>
              <button type="button" onClick={() => setShowPredictModal(false)} className="text-slate-400 hover:text-white">
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-slate-400">Amount ($)</span>
                <input
                  type="number"
                  step="0.01"
                  required
                  value={predictForm.amount}
                  onChange={(e) => setPredictForm({ ...predictForm, amount: Number(e.target.value) })}
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-white"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Merchant Category</span>
                <select
                  value={predictForm.merchant_category}
                  onChange={(e) => setPredictForm({ ...predictForm, merchant_category: e.target.value })}
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-white"
                >
                  {(categories.length ? categories : ["crypto", "electronics", "gift_cards", "wire_transfer", "grocery", "dining", "retail"]).map((c) => (
                    <option key={c} value={c}>{c.replace("_", " ")}</option>
                  ))}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Model</span>
                <select
                  value={predictForm.model_name}
                  onChange={(e) => setPredictForm({ ...predictForm, model_name: e.target.value })}
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-white"
                >
                  <option value="xgboost">XGBoost (Best PR-AUC)</option>
                  <option value="random_forest">Random Forest</option>
                  <option value="pytorch_nn">PyTorch Neural Network</option>
                  <option value="logistic_regression">Logistic Regression</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Customer Avg ($)</span>
                <input
                  type="number"
                  value={predictForm.customer_avg_amount}
                  onChange={(e) => setPredictForm({ ...predictForm, customer_avg_amount: Number(e.target.value) })}
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-white"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Geo Distance (km)</span>
                <input
                  type="number"
                  value={predictForm.geo_distance_km}
                  onChange={(e) => setPredictForm({ ...predictForm, geo_distance_km: Number(e.target.value) })}
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-white"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">24h Velocity</span>
                <input
                  type="number"
                  value={predictForm.tx_frequency_24h}
                  onChange={(e) => setPredictForm({ ...predictForm, tx_frequency_24h: Number(e.target.value) })}
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-white"
                />
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Device Status</span>
                <select
                  value={predictForm.device_consistency}
                  onChange={(e) => setPredictForm({ ...predictForm, device_consistency: Number(e.target.value) })}
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-white"
                >
                  <option value={0}>New / Unseen Device</option>
                  <option value={1}>Known Trusted Device</option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-slate-400">Shared IP Accounts</span>
                <input
                  type="number"
                  value={predictForm.ip_account_count_prior}
                  onChange={(e) => setPredictForm({ ...predictForm, ip_account_count_prior: Number(e.target.value) })}
                  className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-1.5 text-white"
                />
              </label>
            </div>

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowPredictModal(false)}
                className="rounded-lg border border-slate-700 px-4 py-2 text-xs text-slate-300 hover:text-white"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={predictBusy}
                className="rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-navy-950 hover:bg-sky-400 disabled:opacity-60"
              >
                {predictBusy ? "Scoring..." : "Run Prediction + SHAP"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
