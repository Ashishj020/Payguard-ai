import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  Bot,
  Cpu,
  LayoutDashboard,
  ListFilter,
  LogIn,
  LogOut,
  Network,
  Radio,
  Shield,
  Zap,
  X,
} from "lucide-react";
import { api } from "./services/api";
import { useLiveStream, type LiveEvent } from "./hooks/useLiveStream";
import type { AuthUser, DashboardSummary, TransactionRecord } from "./types";
import { OverviewPage } from "./pages/OverviewPage";
import { TransactionsPage } from "./pages/TransactionsPage";
import { InvestigationsPage } from "./pages/InvestigationsPage";
import { ModelLabPage } from "./pages/ModelLabPage";
import { GraphExplorerPage } from "./pages/GraphExplorerPage";
import { RagEvalPage } from "./pages/RagEvalPage";

type PageKey = "overview" | "transactions" | "investigations" | "models" | "graph" | "rag";

const NAV_ITEMS: Array<{ key: PageKey; label: string; icon: React.ComponentType<any> }> = [
  { key: "overview", label: "Overview", icon: LayoutDashboard },
  { key: "transactions", label: "Transaction Explorer", icon: ListFilter },
  { key: "investigations", label: "AI Investigation Center", icon: Bot },
  { key: "models", label: "Model Laboratory", icon: Cpu },
  { key: "graph", label: "Knowledge Graph", icon: Network },
  { key: "rag", label: "RAG Evaluation", icon: BookOpen },
];

export default function App() {
  const [page, setPage] = useState<PageKey>("overview");
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshToken, setRefreshToken] = useState(0);
  const [toast, setToast] = useState<string | null>(null);

  const [selectedTxId, setSelectedTxId] = useState<string | null>(null);
  const [launchInvTxId, setLaunchInvTxId] = useState<string | null>(null);
  const [graphEntityId, setGraphEntityId] = useState<string | null>(null);

  const [showSimMenu, setShowSimMenu] = useState(false);
  const [simBusy, setSimBusy] = useState(false);

  const [user, setUser] = useState<AuthUser>({
    username: "demo_analyst",
    role: "analyst",
    authenticated: false,
  });
  const [showLogin, setShowLogin] = useState(false);
  const [loginForm, setLoginForm] = useState({ username: "analyst", password: "payguard-analyst" });
  const [loginErr, setLoginErr] = useState<string | null>(null);

  const showNotice = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast(null), 4200);
  }, []);

  const loadSummary = useCallback(async () => {
    try {
      const s = await api.dashboardSummary();
      setSummary(s);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSummary();
  }, [loadSummary, refreshToken]);

  const handleWsEvent = useCallback(
    (evt: LiveEvent) => {
      if (evt.event === "new_prediction") {
        const d = evt.data;
        showNotice(
          `Live tx ${d.transaction_id}: $${Number(d.amount).toFixed(0)} · Score ${d.risk_score} (${d.risk_category})`
        );
        setRefreshToken((n) => n + 1);
      } else if (evt.event === "investigation_completed") {
        showNotice(`Investigation ${evt.data.investigation_id} completed (${evt.data.final_risk_level}).`);
        setRefreshToken((n) => n + 1);
      }
    },
    [showNotice]
  );

  const { connected } = useLiveStream(handleWsEvent);

  const handleSimulate = async (profile: "random" | "low" | "high" | "ring") => {
    setShowSimMenu(false);
    setSimBusy(true);
    try {
      await api.simulateTransaction(profile);
    } finally {
      setSimBusy(false);
    }
  };

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoginErr(null);
    try {
      const res = await api.login(loginForm.username, loginForm.password);
      localStorage.setItem("payguard_token", res.access_token);
      setUser({ username: res.username, role: res.role, full_name: res.full_name, authenticated: true });
      setShowLogin(false);
      showNotice(`Signed in as ${res.full_name}`);
    } catch (err: any) {
      setLoginErr(err.message || "Login failed");
    }
  };

  const handleLogout = () => {
    localStorage.removeItem("payguard_token");
    setUser({ username: "demo_analyst", role: "analyst", authenticated: false });
    showNotice("Signed out (switched to demo analyst view).");
  };

  const goSelectTx = (tx: TransactionRecord) => {
    setSelectedTxId(tx.transaction_id);
    setPage("transactions");
  };

  const goInvestigate = (txId: string) => {
    setLaunchInvTxId(txId);
    setPage("investigations");
  };

  const goGraph = (entityId: string) => {
    setGraphEntityId(entityId);
    setPage("graph");
  };

  const pageTitle = NAV_ITEMS.find((n) => n.key === page)?.label || "Overview";
  const modes = summary?.system_modes;

  return (
    <div className="flex min-h-screen bg-navy-950 text-slate-100">
      {/* Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-800/80 bg-navy-900 lg:flex">
        <div className="flex items-center gap-3 border-b border-slate-800/80 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-blue-600 shadow-lg shadow-sky-500/20">
            <Shield className="h-5 w-5 text-navy-950" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">PayGuard AI</div>
            <div className="text-[10px] font-medium uppercase tracking-wider text-sky-400">
              Fraud Intelligence
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = page === item.key;
            return (
              <button
                key={item.key}
                onClick={() => setPage(item.key)}
                className={`flex w-full items-center gap-3 rounded-lg px-3.5 py-2.5 text-xs font-medium transition ${
                  active
                    ? "border border-sky-500/30 bg-sky-500/12 text-sky-300 shadow-sm"
                    : "border border-transparent text-slate-400 hover:bg-navy-800/70 hover:text-slate-100"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* System Status Modes */}
        <div className="border-t border-slate-800/80 p-4 space-y-2 text-[10px]">
          <div className="font-semibold uppercase tracking-wider text-slate-500">Runtime Backends</div>
          <div className="space-y-1 font-mono text-slate-400">
            <div className="flex justify-between">
              <span>DB</span>
              <span className={modes?.database?.includes("postgres") ? "text-emerald-300" : "text-amber-300"}>
                {modes?.database?.includes("postgres") ? "PostgreSQL" : "SQLite Fallback"}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Graph</span>
              <span className={modes?.knowledge_graph === "neo4j_live" ? "text-emerald-300" : "text-amber-300"}>
                {modes?.knowledge_graph === "neo4j_live" ? "Neo4j Live" : "NetworkX Mirror"}
              </span>
            </div>
            <div className="flex justify-between">
              <span>RAG</span>
              <span className={modes?.rag_engine?.includes("sentence") ? "text-emerald-300" : "text-amber-300"}>
                {modes?.rag_engine?.includes("sentence") ? "FAISS + MiniLM" : "TF-IDF Fallback"}
              </span>
            </div>
            <div className="flex justify-between">
              <span>LLM</span>
              <span className={modes?.llm_mode?.startsWith("gemini") ? "text-emerald-300" : "text-amber-300"}>
                {modes?.llm_mode?.startsWith("gemini") ? "Gemini Live" : "Deterministic"}
              </span>
            </div>
          </div>
          <div className="pt-2">
            {user.authenticated ? (
              <button
                onClick={handleLogout}
                className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-navy-800 py-1.5 text-[11px] text-slate-300 hover:text-white"
              >
                <LogOut className="h-3.5 w-3.5" /> {user.username} (Sign Out)
              </button>
            ) : (
              <button
                onClick={() => setShowLogin(true)}
                className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-navy-800 py-1.5 text-[11px] text-slate-200 hover:border-sky-500/50"
              >
                <LogIn className="h-3.5 w-3.5" /> Analyst Sign In
              </button>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top bar */}
        <header className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-navy-900/90 px-6 py-3.5 backdrop-blur-md">
          <div className="flex items-center gap-3">
            <h1 className="text-base font-semibold text-white">{pageTitle}</h1>
            <span className="hidden rounded-full border border-slate-700/80 bg-navy-800 px-2.5 py-0.5 text-[10px] font-medium text-slate-400 sm:inline-flex">
              Synthetic Dataset · Demo Mode
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            {/* WebSocket indicator */}
            <div
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
                connected
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-slate-700 bg-navy-800 text-slate-400"
              }`}
            >
              <Radio className={`h-3 w-3 ${connected ? "animate-pulse" : ""}`} />
              {connected ? "Live Stream" : "Reconnecting"}
            </div>

            {/* Simulate transaction dropdown */}
            <div className="relative">
              <button
                disabled={simBusy}
                onClick={() => setShowSimMenu((v) => !v)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-navy-950 transition hover:bg-sky-400 disabled:opacity-60"
              >
                <Zap className="h-3.5 w-3.5" />
                {simBusy ? "Streaming..." : "Simulate Tx"}
              </button>
              {showSimMenu && (
                <div className="absolute right-0 mt-1.5 w-48 rounded-xl border border-slate-700 bg-navy-900 p-1.5 shadow-xl">
                  {[
                    { id: "random", label: "Random Realistic Tx" },
                    { id: "high", label: "Simulate ATO High-Risk" },
                    { id: "ring", label: "Simulate Fraud Ring Tx" },
                    { id: "low", label: "Simulate Routine Low-Risk" },
                  ].map((opt) => (
                    <button
                      key={opt.id}
                      onClick={() => handleSimulate(opt.id as any)}
                      className="block w-full rounded-lg px-3 py-2 text-left text-xs text-slate-200 hover:bg-navy-800 hover:text-sky-300"
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Mobile nav */}
        <div className="flex gap-1 overflow-x-auto border-b border-slate-800 bg-navy-900 px-4 py-2 lg:hidden">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.key}
              onClick={() => setPage(item.key)}
              className={`shrink-0 rounded-md px-3 py-1.5 text-[11px] font-medium ${
                page === item.key ? "bg-sky-500/20 text-sky-300" : "text-slate-400"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        <main className="flex-1 p-6">
          {page === "overview" && (
            <OverviewPage
              summary={summary}
              loading={loading}
              onSelectTx={goSelectTx}
              onInvestigateTx={goInvestigate}
              onNavigate={(p) => setPage(p as PageKey)}
            />
          )}
          {page === "transactions" && (
            <TransactionsPage
              selectedTxId={selectedTxId}
              onClearSelected={() => setSelectedTxId(null)}
              onInvestigate={goInvestigate}
              onViewGraph={goGraph}
              refreshToken={refreshToken}
            />
          )}
          {page === "investigations" && (
            <InvestigationsPage
              launchTxId={launchInvTxId}
              onLaunchHandled={() => setLaunchInvTxId(null)}
              onExploreGraph={goGraph}
            />
          )}
          {page === "models" && <ModelLabPage />}
          {page === "graph" && (
            <GraphExplorerPage
              initialEntityId={graphEntityId}
              onClearInitial={() => setGraphEntityId(null)}
            />
          )}
          {page === "rag" && <RagEvalPage />}
        </main>
      </div>

      {/* Live WebSocket toast */}
      {toast && (
        <div className="fixed bottom-5 right-5 z-50 flex items-center gap-2 rounded-xl border border-sky-500/40 bg-navy-900 px-4 py-3 text-xs text-slate-100 shadow-2xl">
          <Activity className="h-4 w-4 text-sky-400" />
          <span>{toast}</span>
        </div>
      )}

      {/* Login Modal */}
      {showLogin && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm">
          <form onSubmit={handleLogin} className="panel-card w-full max-w-sm rounded-2xl p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-semibold text-white">Analyst Authentication</h3>
              <button type="button" onClick={() => setShowLogin(false)} className="text-slate-400 hover:text-white">
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-xs text-slate-400">
              Demo credentials: <code className="text-sky-300">analyst</code> /{" "}
              <code className="text-sky-300">payguard-analyst</code>
            </p>
            {loginErr && (
              <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
                {loginErr}
              </div>
            )}
            <input
              value={loginForm.username}
              onChange={(e) => setLoginForm({ ...loginForm, username: e.target.value })}
              placeholder="Username"
              className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-white"
            />
            <input
              type="password"
              value={loginForm.password}
              onChange={(e) => setLoginForm({ ...loginForm, password: e.target.value })}
              placeholder="Password"
              className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-white"
            />
            <button
              type="submit"
              className="w-full rounded-lg bg-sky-500 py-2 text-xs font-semibold text-navy-950 hover:bg-sky-400"
            >
              Sign In (HS256 JWT)
            </button>
          </form>
        </div>
      )}
    </div>
  );
}
