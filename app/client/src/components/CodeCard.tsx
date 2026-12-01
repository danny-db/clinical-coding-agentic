import type { CodedAllergy } from "../api";

const CONFIDENCE_STYLES: Record<CodedAllergy["confidence"], { pill: string; label: string }> = {
  high: { pill: "bg-emerald-100 text-emerald-800", label: "High confidence" },
  medium: { pill: "bg-amber-100 text-amber-800", label: "Medium confidence" },
  low: { pill: "bg-rose-100 text-rose-800", label: "Low confidence" },
};

/** Three dots showing confidence at a glance, with the text label as the accessible name. */
function ConfidenceDots({ level }: { level: CodedAllergy["confidence"] }) {
  const filled = level === "high" ? 3 : level === "medium" ? 2 : 1;
  const colour =
    level === "high" ? "bg-emerald-500" : level === "medium" ? "bg-amber-500" : "bg-rose-500";
  return (
    <span className="flex items-center gap-1" title={CONFIDENCE_STYLES[level].label}>
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className={`h-1.5 w-1.5 rounded-full ${i < filled ? colour : "bg-line"}`}
        />
      ))}
    </span>
  );
}

export default function CodeCard({ coded }: { coded: CodedAllergy }) {
  const styles = CONFIDENCE_STYLES[coded.confidence];
  const uncoded = !coded.icd10_code;

  return (
    <article
      className={`card p-4 ${uncoded ? "border-dashed border-amber-300 bg-amber-50/40" : ""}`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-ink-500">
            Allergen
          </div>
          <h3 className="truncate text-base font-semibold text-ink-900">{coded.allergy}</h3>
          {coded.severity && (
            <div className="mt-0.5 text-xs text-ink-500">Severity {coded.severity}</div>
          )}
        </div>

        <div className="text-right">
          {uncoded ? (
            <span className="rounded-md bg-amber-100 px-2 py-1 text-xs font-semibold text-amber-800">
              No code assigned
            </span>
          ) : (
            <span className="rounded-md bg-accent-600 px-2.5 py-1 font-mono text-sm font-bold tracking-wide text-white">
              {coded.icd10_code}
            </span>
          )}
          <div className="mt-1.5 flex items-center justify-end gap-2">
            <ConfidenceDots level={coded.confidence} />
            <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${styles.pill}`}>
              {coded.confidence}
            </span>
          </div>
        </div>
      </div>

      {coded.icd10_description && (
        <p className="mt-3 border-l-2 border-accent-500 pl-3 text-sm italic text-ink-700">
          “{coded.icd10_description}”
        </p>
      )}

      <p className="mt-3 text-sm leading-relaxed text-ink-700">{coded.rationale}</p>

      {coded.source_document && (
        <div className="mt-3 flex items-center gap-1.5 border-t border-line pt-2.5">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-ink-500">
            Source
          </span>
          <span className="truncate font-mono text-[11px] text-ink-500">
            {coded.source_document}
          </span>
        </div>
      )}
    </article>
  );
}
