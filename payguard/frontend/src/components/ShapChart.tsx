import React from "react";
import type { ShapExplanation } from "../types";

export function ShapWaterfallChart({ explanation }: { explanation?: ShapExplanation | null }) {
  if (!explanation || !explanation.top_features?.length) {
    return (
      <div className="rounded-lg border border-slate-800 bg-navy-900/60 p-4 text-xs text-slate-400">
        No SHAP feature attributions available for this record yet.
      </div>
    );
  }

  const items = explanation.top_features.slice(0, 10);
  const maxAbs = Math.max(...items.map((x) => Math.abs(x.shap_value)), 0.01);

  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between text-[11px] text-slate-400">
        <span>
          Base log-odds: <span className="font-mono text-slate-300">{explanation.base_value.toFixed(3)}</span>
        </span>
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1">
            <span className="inline-block h-2 w-2 rounded-sm bg-emerald-400" />
            Lowers Risk
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block h-2 w-2 rounded-sm bg-rose-400" />
            Raises Risk
          </span>
        </div>
      </div>

      <div className="space-y-2">
        {items.map((f) => {
          const pct = Math.min(100, (Math.abs(f.shap_value) / maxAbs) * 100);
          const isPos = f.shap_value >= 0;
          return (
            <div key={f.feature} className="grid grid-cols-12 items-center gap-2 text-xs">
              <div className="col-span-5 truncate pr-1">
                <div className="truncate font-medium text-slate-200" title={f.label}>
                  {f.label}
                </div>
                <div className="font-mono text-[10px] text-slate-500">
                  val: {f.value === null || f.value === undefined ? "imputed" : String(f.value)}
                </div>
              </div>
              <div className="col-span-5 flex items-center">
                {/* Left half (negative) */}
                <div className="flex w-1/2 justify-end pr-0.5">
                  {!isPos && (
                    <div
                      className="h-3.5 rounded-l bg-gradient-to-l from-emerald-400 to-emerald-500/70 transition-all"
                      style={{ width: `${Math.max(4, pct)}%` }}
                    />
                  )}
                </div>
                {/* Center axis */}
                <div className="h-5 w-px bg-slate-600/80" />
                {/* Right half (positive) */}
                <div className="flex w-1/2 justify-start pl-0.5">
                  {isPos && (
                    <div
                      className="h-3.5 rounded-r bg-gradient-to-r from-rose-500/75 to-rose-400 transition-all"
                      style={{ width: `${Math.max(4, pct)}%` }}
                    />
                  )}
                </div>
              </div>
              <div
                className={`col-span-2 text-right font-mono text-[11px] tabular-nums ${
                  isPos ? "text-rose-300" : "text-emerald-300"
                }`}
              >
                {isPos ? "+" : ""}
                {f.shap_value.toFixed(3)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
