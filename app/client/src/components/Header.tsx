import type { AppConfig } from "../api";

interface Props {
  config: AppConfig | null;
}

/** Chip showing one piece of the workspace wiring, so a viewer can see what the demo points at. */
function Chip({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline gap-1.5 rounded-md border border-line bg-ground px-2.5 py-1">
      <span className="text-[10px] font-semibold uppercase tracking-wide text-ink-500">
        {label}
      </span>
      <span className="font-mono text-[11px] text-ink-700">{value}</span>
    </div>
  );
}

export default function Header({ config }: Props) {
  return (
    <header className="border-b border-line bg-surface">
      <div className="h-1 bg-gradient-to-r from-accent-700 via-accent-500 to-accent-100" />
      <div className="flex flex-wrap items-center justify-between gap-4 px-6 py-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-accent-600 text-lg font-bold text-white">
            ⊕
          </div>
          <div>
            <h1 className="text-lg font-semibold leading-tight text-ink-900">
              Clinical Coding Assistant
            </h1>
            <p className="text-xs text-ink-500">
              ICD-10-AM coding from HL7 records &middot; Genie + AI Search on Databricks
            </p>
          </div>
        </div>

        {config && (
          <div className="flex flex-wrap items-center gap-2">
            <Chip label="catalog" value={`${config.catalog}.${config.schema}`} />
            <Chip label="model" value={config.llm_endpoint} />
            <Chip
              label="index"
              value={config.ai_search_index.split(".").slice(-1)[0] ?? ""}
            />
            {/* Whether the Genie space has been found is the single most useful
                signal when the setup job has not run yet. */}
            <div
              className="flex items-center gap-1.5 rounded-md border border-line bg-ground px-2.5 py-1"
              title={
                config.genie_space_id
                  ? `Genie space ${config.genie_space_id}`
                  : `No Genie space titled "${config.genie_space_title}" found — run the setup job`
              }
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  config.genie_space_id ? "bg-emerald-500" : "bg-amber-500"
                }`}
              />
              <span className="text-[10px] font-semibold uppercase tracking-wide text-ink-500">
                genie
              </span>
              <span className="font-mono text-[11px] text-ink-700">
                {config.genie_space_id ? "connected" : "not found"}
              </span>
            </div>
          </div>
        )}
      </div>
    </header>
  );
}
