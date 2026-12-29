import React from "react";
import type { RiskCategory } from "../types";

export const RISK_COLORS: Record<RiskCategory, string> = {
  Low: "#10B981",
  Medium: "#F59E0B",
  High: "#FB923C",
  Critical: "#F43F5E",
};

export function RiskBadge({
  category,
  score,
}: {
  category?: RiskCategory | string | null;
  score?: number | null;
}) {
  const cat = (category || "Low") as RiskCategory;
  const styles: Record<string, string> = {
    Low: "bg-emerald-500/12 text-emerald-300 border-emerald-500/25",
    Medium: "bg-amber-500/12 text-amber-300 border-amber-500/25",
    High: "bg-orange-500/12 text-orange-300 border-orange-500/25",
    Critical: "bg-rose-500/15 text-rose-300 border-rose-500/35",
  };
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium tabular-nums ${
        styles[cat] || styles.Low
      }`}
    >
      <span
        className="h-1.5 w-1.5 rounded-full"
        style={{ backgroundColor: RISK_COLORS[cat] || "#10B981" }}
      />
      {cat}
      {score !== null && score !== undefined ? ` · ${score}` : ""}
    </span>
  );
}

export function ScoreBar({ score }: { score: number | null | undefined }) {
  const val = Math.max(0, Math.min(100, score ?? 0));
  const color =
    val >= 80 ? "#F43F5E" : val >= 60 ? "#FB923C" : val >= 30 ? "#F59E0B" : "#10B981";
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-800">
        <div
          className="h-full rounded-full transition-all duration-300"
          style={{ width: `${val}%`, backgroundColor: color }}
        />
      </div>
      <span className="font-mono text-xs text-slate-200 tabular-nums w-7 text-right">{val}</span>
    </div>
  );
}

export function formatCurrency(amount: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: amount >= 1000 ? 0 : 2,
  }).format(amount);
}

export function formatTime(iso: string): string {
  try {
    const d = new Date(iso);
    return d.toLocaleString("en-US", {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}
