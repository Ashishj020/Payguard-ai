import type {
  DashboardSummary,
  EvaluationReport,
  GraphSubgraphResponse,
  InvestigationDetail,
  InvestigationListItem,
  RagDocument,
  RagEvalResponse,
  RagPassage,
  SuspiciousCluster,
  TransactionRecord,
} from "../types";

const API_BASE = import.meta.env.VITE_API_URL || "";

function getToken(): string | null {
  try {
    return localStorage.getItem("payguard_token");
  } catch {
    return null;
  }
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const token = getToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(init?.headers as Record<string, string>),
  };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  const resp = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      msg = data.detail || msg;
    } catch {
      /* ignore */
    }
    throw new Error(msg);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<{ status: string; services: Record<string, any> }>("/api/health"),

  login: (username: string, password: string) =>
    apiFetch<{ access_token: string; username: string; role: string; full_name: string }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),

  dashboardSummary: () => apiFetch<DashboardSummary>("/api/dashboard/summary"),

  listTransactions: (params: Record<string, string | number | boolean | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== null) qs.set(k, String(v));
    });
    return apiFetch<{
      items: TransactionRecord[];
      total: number;
      page: number;
      page_size: number;
      total_pages: number;
      available_categories: string[];
    }>(`/api/transactions?${qs.toString()}`);
  },

  getTransaction: (id: string) => apiFetch<TransactionRecord>(`/api/transactions/${encodeURIComponent(id)}`),

  predictTransaction: (payload: Record<string, any>) =>
    apiFetch<{ transaction: TransactionRecord; prediction: any }>("/api/transactions/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  simulateTransaction: (riskProfile: "random" | "low" | "high" | "ring" = "random") =>
    apiFetch<{ transaction: TransactionRecord; prediction: any }>(
      `/api/transactions/simulate?risk_profile=${riskProfile}`,
      { method: "POST" }
    ),

  listInvestigations: () => apiFetch<{ items: InvestigationListItem[] }>("/api/investigations"),

  getInvestigation: (id: string) => apiFetch<InvestigationDetail>(`/api/investigations/${encodeURIComponent(id)}`),

  startInvestigation: (transactionId: string, deepInvestigation = true, modelName?: string) =>
    apiFetch<InvestigationDetail>("/api/investigations", {
      method: "POST",
      body: JSON.stringify({
        transaction_id: transactionId,
        deep_investigation: deepInvestigation,
        model_name: modelName || undefined,
      }),
    }),

  submitReview: (id: string, decision: string, notes: string) =>
    apiFetch<any>(`/api/investigations/${encodeURIComponent(id)}/review`, {
      method: "POST",
      body: JSON.stringify({ decision, notes }),
    }),

  modelsEvaluation: () => apiFetch<EvaluationReport>("/api/models/evaluation"),

  ragDocuments: () =>
    apiFetch<{
      backend_mode: string;
      vector_store: string;
      total_documents: number;
      total_chunks: number;
      documents: RagDocument[];
    }>("/api/knowledge/documents"),

  ragEvaluation: (k = 4) => apiFetch<RagEvalResponse>(`/api/knowledge/evaluation?k=${k}`),

  ragSearch: (q: string, topK = 4, synthesize = true) =>
    apiFetch<{
      query: string;
      results: RagPassage[];
      latency_ms: number;
      backend_mode: string;
      vector_store: string;
      prompt_injection_sanitized?: boolean;
      synthesis?: { answer: string; llm_mode: string; citations: string[] };
    }>(`/api/knowledge/search?q=${encodeURIComponent(q)}&top_k=${topK}&synthesize=${synthesize}`),

  graphEntity: (entityId: string, depth = 2) =>
    apiFetch<GraphSubgraphResponse>(`/api/graph/entity/${encodeURIComponent(entityId)}?depth=${depth}`),

  graphClusters: (limit = 10) =>
    apiFetch<{
      backend_mode: string;
      stats: { total_nodes: number; total_edges: number; nodes_by_type: Record<string, number> };
      clusters: SuspiciousCluster[];
      disclaimer: string;
    }>(`/api/graph/clusters?limit=${limit}`),
};

export function getWsUrl(): string {
  const configured = import.meta.env.VITE_WS_URL;
  if (configured) return `${configured}/api/ws/live`;
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/api/ws/live`;
}
