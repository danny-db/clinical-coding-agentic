import type { TraceEvent } from "../api";

interface Props {
  events: TraceEvent[];
  running: boolean;
}

/** Short, readable label for a tool the agent called. */
function toolLabel(tool: string): string {
  if (tool.includes("icd10")) return "AI Search";
  // Genie's MCP tools are named query_space_<space id> / get_space_<space id>.
  if (tool.toLowerCase().includes("genie") || tool.startsWith("query_space") || tool.startsWith("get_space"))
    return "Genie";
  if (tool === "structure") return "Structuring";
  return tool;
}

const KIND_MARK: Record<TraceEvent["kind"], string> = {
  tool_call: "→",
  tool_result: "✓",
  step: "◆",
};

export default function TraceRail({ events, running }: Props) {
  return (
    <section className="card flex min-h-0 flex-col overflow-hidden">
      <div className="flex items-center justify-between border-b border-line px-4 py-3">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-ink-500">
          Agent trace
        </h2>
        {running && (
          <span className="flex items-center gap-1.5 text-[11px] font-medium text-accent-600">
            <span className="animate-pulse-dot h-1.5 w-1.5 rounded-full bg-accent-500" />
            working
          </span>
        )}
      </div>

      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto p-3">
        {events.length === 0 && (
          <p className="px-1 py-2 text-xs text-ink-500">
            Tool calls appear here as the agent works — Genie for the patient record,
            AI Search for the ICD-10 reference text.
          </p>
        )}

        <ol className="space-y-2">
          {events.map((event, i) => (
            <li key={i} className="flex gap-2.5">
              <span
                className={`mt-0.5 font-mono text-xs ${
                  event.kind === "tool_result" ? "text-emerald-600" : "text-accent-600"
                }`}
                aria-hidden
              >
                {KIND_MARK[event.kind]}
              </span>
              <div className="min-w-0 flex-1">
                <div className="text-xs font-semibold text-ink-700">
                  {toolLabel(event.tool)}
                </div>
                {event.detail && (
                  <p className="mt-0.5 break-words text-[11px] leading-relaxed text-ink-500">
                    {event.detail.length > 180
                      ? `${event.detail.slice(0, 180)}…`
                      : event.detail}
                  </p>
                )}
              </div>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
