import React from "react";

/** Lightweight, safe Markdown renderer (no dangerouslySetInnerHTML) for investigation reports. */
export function MarkdownView({ content }: { content: string }) {
  if (!content) return null;
  const lines = content.split("\n");

  const renderInline = (text: string) => {
    const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
    return parts.map((part, i) => {
      if (part.startsWith("**") && part.endsWith("**")) {
        return (
          <strong key={i} className="font-semibold text-slate-100">
            {part.slice(2, -2)}
          </strong>
        );
      }
      if (part.startsWith("`") && part.endsWith("`")) {
        return (
          <code
            key={i}
            className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[11px] text-sky-300"
          >
            {part.slice(1, -1)}
          </code>
        );
      }
      if (part.startsWith("*") && part.endsWith("*")) {
        return (
          <em key={i} className="italic text-slate-300">
            {part.slice(1, -1)}
          </em>
        );
      }
      return <React.Fragment key={i}>{part}</React.Fragment>;
    });
  };

  return (
    <div className="space-y-2.5 text-sm leading-relaxed text-slate-300">
      {lines.map((raw, idx) => {
        const line = raw.trim();
        if (!line) return <div key={idx} className="h-1" />;
        if (line.startsWith("# ")) {
          return (
            <h2 key={idx} className="border-b border-slate-800 pb-2 text-lg font-semibold text-white">
              {renderInline(line.slice(2))}
            </h2>
          );
        }
        if (line.startsWith("## ")) {
          return (
            <h3 key={idx} className="pt-2 text-sm font-semibold uppercase tracking-wider text-sky-300">
              {renderInline(line.slice(3))}
            </h3>
          );
        }
        if (line.startsWith("> ")) {
          return (
            <div
              key={idx}
              className="rounded-lg border border-amber-500/25 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-200"
            >
              {renderInline(line.slice(2))}
            </div>
          );
        }
        if (line.startsWith("- ")) {
          return (
            <div key={idx} className="flex items-start gap-2 pl-2 text-[13px]">
              <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-sky-400/80" />
              <span>{renderInline(line.slice(2))}</span>
            </div>
          );
        }
        return <p key={idx}>{renderInline(line)}</p>;
      })}
    </div>
  );
}
