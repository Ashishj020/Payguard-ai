import React, { useEffect, useState } from "react";
import { BookOpen, Clock, FileText, Search, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Legend,
} from "recharts";
import { api } from "../services/api";
import type { RagDocument, RagEvalResponse, RagPassage } from "../types";
import { MarkdownView } from "../components/MarkdownView";

const EXAMPLE_QUERIES = [
  "account takeover unseen device impossible travel",
  "rapid small dollar card testing velocity burst",
  "shared device or NAT IP address false positive caveat",
  "AI must never automatically freeze accounts without human review",
];

export function RagEvalPage() {
  const [docs, setDocs] = useState<RagDocument[]>([]);
  const [evalRes, setEvalRes] = useState<RagEvalResponse | null>(null);
  const [k, setK] = useState(4);
  const [query, setQuery] = useState(EXAMPLE_QUERIES[0]);
  const [searching, setSearching] = useState(false);
  const [searchResult, setSearchResult] = useState<{
    results: RagPassage[];
    latency_ms: number;
    vector_store: string;
    prompt_injection_sanitized?: boolean;
    synthesis?: { answer: string; llm_mode: string; citations: string[] };
  } | null>(null);

  useEffect(() => {
    api.ragDocuments().then((r) => setDocs(r.documents));
    runSearch(EXAMPLE_QUERIES[0]);
  }, []);

  useEffect(() => {
    api.ragEvaluation(k).then(setEvalRes);
  }, [k]);

  const runSearch = async (q: string) => {
    if (!q.trim()) return;
    setSearching(true);
    setQuery(q);
    try {
      const res = await api.ragSearch(q, k, true);
      setSearchResult(res);
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* KPI strip */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        {[
          { label: `Recall@${k}`, value: evalRes ? `${(evalRes.recall_at_k * 100).toFixed(1)}%` : "—", color: "text-emerald-300" },
          { label: `Precision@${k}`, value: evalRes ? `${(evalRes.precision_at_k * 100).toFixed(1)}%` : "—", color: "text-sky-300" },
          { label: "MRR", value: evalRes ? evalRes.mrr.toFixed(3) : "—", color: "text-cyan-300" },
          { label: "Avg Latency", value: evalRes ? `${evalRes.avg_latency_ms.toFixed(1)} ms` : "—", color: "text-amber-300" },
          { label: "KB Corpus", value: `${docs.length} docs · ${evalRes?.num_chunks ?? 0} chunks`, color: "text-white" },
        ].map((card) => (
          <div key={card.label} className="panel-card rounded-xl p-4">
            <div className="text-[11px] uppercase tracking-wider text-slate-400">{card.label}</div>
            <div className={`mt-1.5 font-mono text-xl font-semibold tabular-nums ${card.color}`}>
              {card.value}
            </div>
          </div>
        ))}
      </div>

      {/* Semantic Search Playground */}
      <div className="panel-card rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-white">Semantic RAG Retrieval Playground</h3>
            <p className="text-xs text-slate-400">
              Engine: <span className="font-mono text-sky-300">{evalRes?.backend_mode || "loading..."}</span> · Store:{" "}
              <span className="font-mono text-slate-300">{evalRes?.vector_store}</span>
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <span>Top K:</span>
            {[2, 3, 4, 6].map((val) => (
              <button
                key={val}
                onClick={() => setK(val)}
                className={`rounded-md border px-2 py-0.5 font-mono text-[11px] ${
                  k === val
                    ? "border-sky-500/50 bg-sky-500/20 text-sky-300"
                    : "border-slate-700 bg-navy-900 text-slate-400"
                }`}
              >
                {val}
              </button>
            ))}
          </div>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            runSearch(query);
          }}
          className="flex gap-2"
        >
          <div className="relative flex-1">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask about fraud typologies, velocity rules, ATO signals, or SOPs..."
              className="w-full rounded-lg border border-slate-700 bg-navy-950 py-2 pl-10 pr-4 text-xs text-white focus:border-sky-500/60 focus:outline-none"
            />
          </div>
          <button
            disabled={searching}
            type="submit"
            className="rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-navy-950 hover:bg-sky-400 disabled:opacity-60"
          >
            {searching ? "Searching..." : "Retrieve"}
          </button>
        </form>

        <div className="flex flex-wrap gap-1.5">
          {EXAMPLE_QUERIES.map((eq) => (
            <button
              key={eq}
              onClick={() => runSearch(eq)}
              className="rounded-full border border-slate-800 bg-navy-950/70 px-3 py-1 text-[11px] text-slate-400 transition hover:border-sky-500/40 hover:text-sky-300"
            >
              {eq}
            </button>
          ))}
        </div>

        {searchResult && (
          <div className="grid gap-4 lg:grid-cols-12 pt-1">
            <div className="space-y-3 lg:col-span-7">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Retrieved Passages ({searchResult.results.length})</span>
                <span className="inline-flex items-center gap-1 font-mono text-[11px] text-emerald-300">
                  <Clock className="h-3 w-3" /> {searchResult.latency_ms} ms
                </span>
              </div>
              {searchResult.results.map((p) => (
                <div key={p.chunk_id} className="rounded-lg border border-slate-800 bg-navy-950/70 p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-sky-300">
                      #{p.rank} · {p.citation}
                    </span>
                    <span className="rounded-full bg-sky-500/15 px-2 py-0.5 font-mono text-[10px] text-sky-300">
                      score {p.score.toFixed(3)}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-slate-300">{p.text}</p>
                </div>
              ))}
            </div>
            <div className="lg:col-span-5">
              <div className="rounded-xl border border-slate-800 bg-navy-950/70 p-4 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-xs font-semibold text-white">
                    <Sparkles className="h-3.5 w-3.5 text-sky-400" /> Grounded Answer
                  </span>
                  <span className="rounded-full border border-amber-500/25 bg-amber-500/10 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                    {searchResult.synthesis?.llm_mode}
                  </span>
                </div>
                {searchResult.synthesis && <MarkdownView content={searchResult.synthesis.answer} />}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Benchmark Evaluation Chart + KB Browser */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="panel-card rounded-xl p-5 lg:col-span-7">
          <h3 className="text-sm font-semibold text-white">Retrieval Quality Across 10 Benchmark Queries</h3>
          <p className="mb-3 text-xs text-slate-400">Real Recall@{k}, Precision@{k}, and Reciprocal Rank per topic</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={evalRes?.per_query || []} margin={{ bottom: 40 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" />
                <XAxis
                  dataKey="topic"
                  angle={-25}
                  textAnchor="end"
                  height={65}
                  tick={{ fill: "#94a3b8", fontSize: 10 }}
                />
                <YAxis domain={[0, 1]} tick={{ fill: "#64748b", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0c1426", borderColor: "#334155", fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="recall_at_k" name={`Recall@${k}`} fill="#10B981" radius={[3, 3, 0, 0]} />
                <Bar dataKey="precision_at_k" name={`Precision@${k}`} fill="#38BDF8" radius={[3, 3, 0, 0]} />
                <Bar dataKey="reciprocal_rank" name="RR" fill="#F59E0B" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card rounded-xl p-5 lg:col-span-5">
          <div className="mb-3 flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-sky-400" />
            <h3 className="text-sm font-semibold text-white">Knowledge Base Corpus</h3>
          </div>
          <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
            {docs.map((d) => (
              <div key={d.doc_id} className="rounded-lg border border-slate-800 bg-navy-950/60 p-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-white">
                    <FileText className="h-3.5 w-3.5 shrink-0 text-sky-400" />
                    <span>{d.title}</span>
                  </div>
                  <span className="shrink-0 font-mono text-[10px] text-slate-400">{d.chunk_count} ch</span>
                </div>
                <div className="mt-1 font-mono text-[10px] text-slate-500">{d.source_file} · {d.word_count} words</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
