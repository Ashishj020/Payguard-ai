import React, { useEffect, useMemo, useState } from "react";
import { AlertCircle, Network, Search, ZoomIn, ZoomOut, RotateCcw } from "lucide-react";
import { api } from "../services/api";
import type { GraphNode, GraphSubgraphResponse, SuspiciousCluster } from "../types";

const NODE_COLORS: Record<string, string> = {
  Customer: "#38BDF8",
  Transaction: "#F43F5E",
  Merchant: "#10B981",
  PaymentCard: "#A78BFA",
  Device: "#F59E0B",
  IPAddress: "#FB923C",
};

interface PositionedNode extends GraphNode {
  x: number;
  y: number;
}

function layoutGraph(nodes: GraphNode[], edges: Array<{ source: string; target: string }>): PositionedNode[] {
  const w = 820;
  const h = 500;
  const cx = w / 2;
  const cy = h / 2;

  const pos = new Map<string, { x: number; y: number; vx: number; vy: number }>();
  const count = Math.max(nodes.length, 1);

  nodes.forEach((n, i) => {
    if (n.is_center) {
      pos.set(n.id, { x: cx, y: cy, vx: 0, vy: 0 });
    } else {
      const ring = 140 + ((i % 3) * 45);
      const angle = (2 * Math.PI * i) / count;
      pos.set(n.id, {
        x: cx + Math.cos(angle) * ring,
        y: cy + Math.sin(angle) * ring,
        vx: 0,
        vy: 0,
      });
    }
  });

  // Deterministic lightweight force relaxation (fast & smooth in browser)
  const iters = 75;
  for (let iter = 0; iter < iters; iter++) {
    for (let i = 0; i < nodes.length; i++) {
      const a = pos.get(nodes[i].id)!;
      for (let j = i + 1; j < nodes.length; j++) {
        const b = pos.get(nodes[j].id)!;
        const dx = b.x - a.x || 0.01;
        const dy = b.y - a.y || 0.01;
        const distSq = dx * dx + dy * dy + 25;
        const force = 2600 / distSq;
        const dist = Math.sqrt(distSq);
        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;
        a.vx -= fx;
        a.vy -= fy;
        b.vx += fx;
        b.vy += fy;
      }
    }

    for (const e of edges) {
      const a = pos.get(e.source);
      const b = pos.get(e.target);
      if (!a || !b) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const targetLen = 78;
      const k = 0.045 * (dist - targetLen);
      const fx = (dx / dist) * k;
      const fy = (dy / dist) * k;
      a.vx += fx;
      a.vy += fy;
      b.vx -= fx;
      b.vy -= fy;
    }

    for (const n of nodes) {
      const p = pos.get(n.id)!;
      if (n.is_center && nodes.length > 12 && nodes.filter((x) => x.is_center).length === 1) {
        p.x = cx;
        p.y = cy;
        continue;
      }
      // Gentle gravity toward center
      p.vx += (cx - p.x) * 0.008;
      p.vy += (cy - p.y) * 0.008;
      p.x = Math.max(42, Math.min(w - 42, p.x + p.vx * 0.35));
      p.y = Math.max(38, Math.min(h - 38, p.y + p.vy * 0.35));
      p.vx *= 0.65;
      p.vy *= 0.65;
    }
  }

  return nodes.map((n) => ({
    ...n,
    x: pos.get(n.id)?.x ?? cx,
    y: pos.get(n.id)?.y ?? cy,
  }));
}

export function GraphExplorerPage({
  initialEntityId,
  onClearInitial,
}: {
  initialEntityId?: string | null;
  onClearInitial?: () => void;
}) {
  const [entityQuery, setEntityQuery] = useState(initialEntityId || "clusters");
  const [data, setData] = useState<GraphSubgraphResponse | null>(null);
  const [clusters, setClusters] = useState<SuspiciousCluster[]>([]);
  const [stats, setStats] = useState<{ total_nodes: number; total_edges: number; nodes_by_type: Record<string, number> } | null>(null);
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [hiddenTypes, setHiddenTypes] = useState<Set<string>>(new Set());
  const [zoom, setZoom] = useState(1);
  const [loading, setLoading] = useState(true);

  const loadGraph = async (id: string) => {
    setLoading(true);
    try {
      const res = await api.graphEntity(id, 2);
      setData(res);
      setEntityQuery(id);
      const center = res.nodes.find((n) => n.is_center) || res.nodes[0] || null;
      setSelectedNode(center);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    api.graphClusters(8).then((res) => {
      setClusters(res.clusters);
      setStats(res.stats);
    });
    loadGraph(initialEntityId || "clusters");
    if (initialEntityId) onClearInitial?.();
  }, [initialEntityId]);

  const visibleNodes = useMemo(
    () => (data?.nodes || []).filter((n) => !hiddenTypes.has(n.type)),
    [data, hiddenTypes]
  );
  const visibleNodeIds = useMemo(() => new Set(visibleNodes.map((n) => n.id)), [visibleNodes]);
  const visibleEdges = useMemo(
    () => (data?.edges || []).filter((e) => visibleNodeIds.has(e.source) && visibleNodeIds.has(e.target)),
    [data, visibleNodeIds]
  );

  const positioned = useMemo(
    () => layoutGraph(visibleNodes, visibleEdges),
    [visibleNodes, visibleEdges]
  );
  const posMap = useMemo(() => new Map(positioned.map((n) => [n.id, n])), [positioned]);

  const toggleType = (t: string) => {
    setHiddenTypes((prev) => {
      const next = new Set(prev);
      if (next.has(t)) next.delete(t);
      else next.add(t);
      return next;
    });
  };

  return (
    <div className="space-y-4">
      {/* Disclaimer */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-500/25 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
        <div className="flex items-center gap-2">
          <AlertCircle className="h-4 w-4 shrink-0 text-amber-300" />
          <span>
            Shared devices or IP addresses are <strong>investigative signals, not proof of fraud</strong> (households, corporate Wi-Fi, VPNs &amp; CGNAT legitimately share infrastructure).
          </span>
        </div>
        <span className="font-mono text-[10px] uppercase text-amber-300">
          Backend: {data?.backend_mode || "loading"}
        </span>
      </div>

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left: Clusters & Stats */}
        <div className="space-y-4 lg:col-span-3">
          <div className="panel-card rounded-xl p-4 space-y-3">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-sky-300">Entity Lookup</h3>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                loadGraph(entityQuery.trim() || "clusters");
              }}
              className="flex gap-1.5"
            >
              <input
                value={entityQuery}
                onChange={(e) => setEntityQuery(e.target.value)}
                placeholder="DEV_..., IP, TXN_..."
                className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-sky-500/60 focus:outline-none"
              />
              <button
                type="submit"
                className="rounded-lg bg-sky-500 px-2.5 py-1.5 text-navy-950 hover:bg-sky-400"
              >
                <Search className="h-3.5 w-3.5" />
              </button>
            </form>
            <button
              onClick={() => loadGraph("clusters")}
              className="w-full rounded-lg border border-slate-700 bg-navy-800 px-3 py-1.5 text-[11px] font-medium text-slate-200 hover:border-sky-500/50"
            >
              Show Suspicious Clusters View
            </button>
            {stats && (
              <div className="grid grid-cols-2 gap-2 pt-1 text-[11px]">
                <div className="rounded-lg bg-navy-950/70 p-2">
                  <div className="text-slate-500">Nodes</div>
                  <div className="font-mono font-semibold text-white">{stats.total_nodes}</div>
                </div>
                <div className="rounded-lg bg-navy-950/70 p-2">
                  <div className="text-slate-500">Edges</div>
                  <div className="font-mono font-semibold text-white">{stats.total_edges}</div>
                </div>
              </div>
            )}
          </div>

          <div className="panel-card rounded-xl p-3 space-y-2">
            <div className="px-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Top Shared Hubs
            </div>
            <div className="max-h-[420px] space-y-1.5 overflow-y-auto pr-1">
              {clusters.map((c) => (
                <button
                  key={c.hub_id}
                  onClick={() => loadGraph(c.hub_id)}
                  className="w-full rounded-lg border border-slate-800 bg-navy-950/60 p-2.5 text-left transition hover:border-sky-500/40"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-[11px] font-semibold text-white">{c.hub_id}</span>
                    <span
                      className="h-2 w-2 shrink-0 rounded-full"
                      style={{ backgroundColor: NODE_COLORS[c.hub_type] || "#94a3b8" }}
                    />
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400">
                    {c.hub_type} · {c.linked_customer_count} accts · {c.flagged_count} flagged
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Center: Interactive Graph SVG Canvas */}
        <div className="panel-card rounded-xl overflow-hidden lg:col-span-6 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
            <div className="flex flex-wrap items-center gap-1.5">
              {Object.entries(NODE_COLORS).map(([type, color]) => {
                const hidden = hiddenTypes.has(type);
                return (
                  <button
                    key={type}
                    onClick={() => toggleType(type)}
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] transition ${
                      hidden
                        ? "border-slate-800 bg-navy-950 text-slate-600 line-through"
                        : "border-slate-700 bg-navy-800 text-slate-200"
                    }`}
                  >
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: color, opacity: hidden ? 0.3 : 1 }} />
                    {type}
                  </button>
                );
              })}
            </div>
            <div className="flex items-center gap-1">
              <button
                onClick={() => setZoom((z) => Math.max(0.65, Number((z - 0.15).toFixed(2))))}
                className="rounded border border-slate-700 p-1 text-slate-300 hover:text-white"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => setZoom((z) => Math.min(1.8, Number((z + 0.15).toFixed(2))))}
                className="rounded border border-slate-700 p-1 text-slate-300 hover:text-white"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => setZoom(1)}
                className="rounded border border-slate-700 p-1 text-slate-300 hover:text-white"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="grid-subtle relative h-[500px] w-full overflow-hidden bg-navy-950/60">
            {loading ? (
              <div className="flex h-full items-center justify-center text-xs text-slate-400">
                Loading knowledge graph relationships...
              </div>
            ) : !positioned.length ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 text-xs text-slate-400">
                <Network className="h-8 w-8 text-slate-600" />
                <span>No matching graph entity found for &quot;{entityQuery}&quot;.</span>
              </div>
            ) : (
              <svg viewBox="0 0 820 500" className="h-full w-full">
                <g transform={`translate(${410 * (1 - zoom)}, ${250 * (1 - zoom)}) scale(${zoom})`}>
                  {visibleEdges.map((e) => {
                    const s = posMap.get(e.source);
                    const t = posMap.get(e.target);
                    if (!s || !t) return null;
                    const active =
                      selectedNode && (e.source === selectedNode.id || e.target === selectedNode.id);
                    return (
                      <line
                        key={e.id}
                        x1={s.x}
                        y1={s.y}
                        x2={t.x}
                        y2={t.y}
                        stroke={active ? "#38BDF8" : "rgba(148,163,184,0.22)"}
                        strokeWidth={active ? 1.8 : 0.9}
                      />
                    );
                  })}

                  {positioned.map((n) => {
                    const isSel = selectedNode?.id === n.id;
                    const color =
                      n.type === "Transaction" && !n.properties?.is_flagged
                        ? "#64748b"
                        : NODE_COLORS[n.type] || "#94a3b8";
                    const r = n.is_center ? 13 : isSel ? 11 : Math.min(10, 5.5 + n.degree * 0.4);
                    return (
                      <g
                        key={n.id}
                        transform={`translate(${n.x}, ${n.y})`}
                        onClick={() => setSelectedNode(n)}
                        className="cursor-pointer"
                      >
                        {isSel && <circle r={r + 5} fill={color} opacity={0.22} />}
                        <circle
                          r={r}
                          fill={color}
                          stroke={isSel ? "#ffffff" : "#0a101e"}
                          strokeWidth={isSel ? 2 : 1.2}
                        />
                        {(n.is_center || isSel || n.degree >= 4) && (
                          <text
                            y={r + 12}
                            textAnchor="middle"
                            fill="#cbd5e1"
                            fontSize={9}
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {n.id.length > 14 ? n.id.slice(0, 12) + "…" : n.id}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </g>
              </svg>
            )}
          </div>
        </div>

        {/* Right: Selected Node Inspector */}
        <div className="panel-card rounded-xl p-4 lg:col-span-3 space-y-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Node Inspector</h3>
          {!selectedNode ? (
            <p className="text-xs text-slate-500">Click any node in the graph to inspect its properties &amp; relationships.</p>
          ) : (
            <div className="space-y-3 text-xs">
              <div>
                <span
                  className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[10px] font-semibold text-navy-950"
                  style={{ backgroundColor: NODE_COLORS[selectedNode.type] || "#94a3b8" }}
                >
                  {selectedNode.type}
                </span>
                <div className="mt-2 break-all font-mono text-sm font-semibold text-white">
                  {selectedNode.id}
                </div>
                <div className="text-[11px] text-slate-400">Connected edges: {selectedNode.degree}</div>
              </div>

              <button
                onClick={() => loadGraph(selectedNode.id)}
                className="w-full rounded-lg border border-sky-500/40 bg-sky-500/10 py-1.5 text-xs font-medium text-sky-300 hover:bg-sky-500/20"
              >
                Re-center on this node
              </button>

              <div className="space-y-1.5 rounded-lg border border-slate-800 bg-navy-950/70 p-3">
                <div className="text-[10px] uppercase tracking-wider text-slate-500">Properties</div>
                {Object.entries(selectedNode.properties || {}).length === 0 ? (
                  <div className="text-slate-500">Identifier node</div>
                ) : (
                  Object.entries(selectedNode.properties).map(([k, v]) => (
                    <div key={k} className="flex justify-between gap-2 font-mono text-[11px]">
                      <span className="text-slate-500">{k}</span>
                      <span className="truncate text-right text-slate-200">{String(v)}</span>
                    </div>
                  ))
                )}
              </div>

              <div className="space-y-1.5">
                <div className="text-[10px] uppercase tracking-wider text-slate-500">Relationships</div>
                <div className="max-h-48 space-y-1 overflow-y-auto pr-1">
                  {visibleEdges
                    .filter((e) => e.source === selectedNode.id || e.target === selectedNode.id)
                    .slice(0, 14)
                    .map((e) => {
                      const peer = e.source === selectedNode.id ? e.target : e.source;
                      return (
                        <button
                          key={e.id}
                          onClick={() => {
                            const next = visibleNodes.find((x) => x.id === peer);
                            if (next) setSelectedNode(next);
                          }}
                          className="flex w-full items-center justify-between rounded border border-slate-800 bg-navy-950/50 px-2 py-1 text-[10px] hover:border-slate-600"
                        >
                          <span className="font-mono text-sky-300">{e.type}</span>
                          <span className="truncate font-mono text-slate-300">{peer}</span>
                        </button>
                      );
                    })}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
