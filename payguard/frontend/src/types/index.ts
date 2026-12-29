export type RiskCategory = "Low" | "Medium" | "High" | "Critical";

export interface ShapFeature {
  feature: string;
  label: string;
  value: number | string | null;
  shap_value: number;
  direction: "increases_risk" | "decreases_risk";
}

export interface ShapExplanation {
  base_value: number;
  top_features: ShapFeature[];
  positive_contributors: ShapFeature[];
  negative_contributors: ShapFeature[];
}

export interface TransactionRecord {
  transaction_id: string;
  timestamp: string;
  customer_id: string;
  card_id: string;
  card_network: string;
  merchant_id: string;
  merchant_name: string;
  merchant_category: string;
  device_id: string;
  ip_address: string;
  amount: number;
  hour: number;
  day_of_week: number;
  is_online: number;
  tx_frequency_24h: number;
  time_since_prev_tx_min: number | null;
  geo_distance_km: number | null;
  device_consistency: number;
  customer_avg_amount: number;
  customer_std_amount: number;
  ip_account_count_prior: number;
  device_account_count_prior: number;
  ground_truth_fraud?: number | null;
  fraud_scenario?: string | null;
  is_synthetic: boolean;
  fraud_probability: number | null;
  risk_score: number | null;
  risk_category: RiskCategory | null;
  predicted_fraud: boolean | null;
  model_name: string | null;
  model_version: string | null;
  threshold_used?: number | null;
  latency_ms?: number | null;
  top_contributing_features?: ShapFeature[];
  shap_explanation?: ShapExplanation;
  investigations?: Array<{
    id: string;
    status: string;
    final_risk_level: RiskCategory;
    final_risk_score: number;
    llm_mode: string;
    created_at: string;
  }>;
}

export interface DashboardSummary {
  kpis: {
    transactions_processed: number;
    transactions_flagged: number;
    high_risk_transactions: number;
    fraud_rate: number;
    avg_transaction_value: number;
    investigations_total: number;
    pending_human_reviews: number;
  };
  risk_distribution: Array<{ category: RiskCategory; count: number }>;
  volume_timeline: Array<{ date: string; total: number; flagged: number; volume: number }>;
  recent_suspicious: TransactionRecord[];
  system_modes: {
    database: string;
    cache: string;
    knowledge_graph: string;
    rag_engine: string;
    llm_mode: string;
    data_label: string;
  };
}

export interface TraceEntry {
  step: number;
  node_name: string;
  agent_title: string;
  status: string;
  attempt: number;
  started_at: string;
  duration_ms: number;
  input_summary: string;
  output_summary: string;
  error?: string | null;
}

export interface RagPassage {
  rank: number;
  score: number;
  chunk_id: string;
  source_file: string;
  title: string;
  section: string;
  citation: string;
  source_note: string;
  text: string;
}

export interface InvestigationListItem {
  id: string;
  transaction_id: string;
  status: string;
  llm_mode: string;
  final_risk_level: RiskCategory;
  final_risk_score: number;
  confidence: number;
  human_review_required: boolean;
  human_review_decision?: string | null;
  total_duration_ms: number;
  created_at: string;
}

export interface InvestigationDetail {
  id: string;
  transaction_id: string;
  status: string;
  llm_mode: string;
  final_risk_level: RiskCategory;
  final_risk_score: number;
  confidence: number;
  human_review_required: boolean;
  human_review_decision?: string | null;
  human_reviewer?: string | null;
  human_review_notes?: string | null;
  final_report_md: string;
  summary: {
    transaction_summary: Record<string, any>;
    rag_findings: {
      query?: string;
      backend_mode?: string;
      vector_store?: string;
      latency_ms?: number;
      passages?: RagPassage[];
      citations?: string[];
      summary?: string;
    };
    graph_findings: {
      backend_mode?: string;
      graph_risk_score?: number;
      summary?: string;
      caveat?: string;
      cypher_queries_executed?: string[];
      device_analysis?: Record<string, any>;
      ip_analysis?: Record<string, any>;
      merchant_analysis?: Record<string, any>;
      signals?: Array<{ type: string; severity: string; summary: string }>;
    };
    risk_assessment: {
      final_risk_score: number;
      final_risk_level: RiskCategory;
      confidence: number;
      supporting_evidence: string[];
      contradicting_evidence: string[];
      key_typologies: string[];
      uncertainty_notes: string[];
    };
    final_report: {
      executive_summary: string;
      recommended_action: string;
      human_review_required: boolean;
      llm_mode: string;
      citations: string[];
      report_markdown: string;
    };
  };
  findings: Array<{
    agent_name: string;
    finding_type: string;
    severity: string;
    summary: string;
    evidence: Record<string, any>;
  }>;
  trace: TraceEntry[];
  created_by: string;
  total_duration_ms: number;
  created_at: string;
  prediction?: {
    fraud_probability: number;
    risk_score: number;
    risk_category: RiskCategory;
    model_name: string;
    model_version: string;
    shap_explanation?: ShapExplanation;
  } | null;
}

export interface ModelMetricsBlock {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc: number;
  fpr: number;
  fnr: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
}

export interface ModelEvalItem {
  name: string;
  display_name: string;
  framework: string;
  version: string;
  train_time_s: number;
  inference_latency_ms: number;
  optimal_threshold: number;
  metrics_default_threshold: ModelMetricsBlock;
  metrics_optimal_threshold: ModelMetricsBlock;
  threshold_sweep: Array<{
    threshold: number;
    precision: number;
    recall: number;
    f1: number;
    fpr: number;
    fnr: number;
    tp: number;
    fp: number;
    fn: number;
    tn: number;
  }>;
  roc_curve: Array<{ x: number; y: number }>;
  pr_curve: Array<{ x: number; y: number }>;
  feature_importance: Array<{ feature: string; label: string; importance: number }>;
  hyperparameters: Record<string, any>;
}

export interface EvaluationReport {
  version: string;
  trained_at: string;
  seed: number;
  split_strategy: string;
  best_model_by_pr_auc: string;
  dataset_summary: Record<string, any>;
  split_sizes: { train: number; validation: number; test: number };
  smote_ablation: Record<string, any>;
  models: Record<string, ModelEvalItem>;
  shap_summaries: Record<
    string,
    {
      model_name: string;
      base_value: number;
      n_samples: number;
      global_importance: Array<{ feature: string; label: string; mean_abs_shap: number }>;
      beeswarm: Array<{
        feature: string;
        label: string;
        mean_abs_shap: number;
        points: Array<{ shap: number; feature_norm: number }>;
      }>;
    }
  >;
  training_curves: {
    pytorch_nn?: Array<{ epoch: number; train_loss: number; val_pr_auc: number }>;
  };
}

export interface GraphNode {
  id: string;
  type: "Customer" | "Transaction" | "Merchant" | "PaymentCard" | "Device" | "IPAddress" | string;
  label: string;
  degree: number;
  is_center?: boolean;
  properties: Record<string, any>;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  type: string;
}

export interface GraphSubgraphResponse {
  entity_id: string;
  entity_type: string;
  found: boolean;
  backend_mode: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
  clusters?: SuspiciousCluster[];
  summary: Record<string, any>;
}

export interface SuspiciousCluster {
  hub_id: string;
  hub_type: string;
  merchant_name?: string;
  merchant_category?: string;
  linked_customer_count: number;
  transaction_count: number;
  flagged_count: number;
  avg_risk_score: number;
  linked_customers: string[];
  sample_transactions: string[];
  signal_type: string;
  note: string;
}

export interface RagDocument {
  doc_id: string;
  source_file: string;
  title: string;
  word_count: number;
  chunk_count: number;
  preview: string;
}

export interface RagEvalResponse {
  k: number;
  num_queries: number;
  num_documents: number;
  num_chunks: number;
  backend_mode: string;
  vector_store: string;
  recall_at_k: number;
  precision_at_k: number;
  mrr: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  per_query: Array<{
    topic: string;
    query: string;
    expected_sources: string[];
    retrieved_sources: string[];
    recall_at_k: number;
    precision_at_k: number;
    reciprocal_rank: number;
    latency_ms: number;
  }>;
}

export interface AuthUser {
  username: string;
  role: string;
  full_name?: string;
  token?: string;
  authenticated: boolean;
}
