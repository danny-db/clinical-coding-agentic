import type { PatientDetail } from "../api";

interface Props {
  detail: PatientDetail | null;
  loading: boolean;
  onCode: () => void;
  coding: boolean;
}

export default function SegmentPanel({ detail, loading, onCode, coding }: Props) {
  return (
    <section className="card flex min-h-0 flex-col overflow-hidden">
      <div className="border-b border-line px-4 py-3">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-ink-500">
          HL7 AL1 segments
        </h2>
      </div>

      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto p-3">
        {loading && (
          <ul className="space-y-2">
            {Array.from({ length: 3 }).map((_, i) => (
              <li key={i} className="h-12 animate-pulse rounded-lg bg-ground" />
            ))}
          </ul>
        )}

        {!loading && !detail && (
          <p className="px-1 py-2 text-sm text-ink-500">
            Select a patient to see their recorded allergies.
          </p>
        )}

        {!loading && detail && (
          <ul className="space-y-2">
            {detail.segments.map((segment, i) => (
              <li key={`${segment.set_id}-${i}`} className="rounded-lg border border-line p-2.5">
                <div className="flex items-start justify-between gap-2">
                  <span className="text-sm font-medium text-ink-900">
                    {segment.allergen || "—"}
                  </span>
                  {segment.severity && (
                    <span className="shrink-0 rounded bg-ground px-1.5 py-0.5 font-mono text-[10px] text-ink-700">
                      {segment.severity}
                    </span>
                  )}
                </div>
                <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10px] text-ink-300">
                  <span>AL1_1 {segment.set_id || "—"}</span>
                  <span>AL1_2 {segment.allergen_type || "—"}</span>
                  {segment.reaction && <span>AL1_5 {segment.reaction}</span>}
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="border-t border-line p-3">
        <button
          type="button"
          onClick={onCode}
          disabled={!detail || coding}
          className="w-full rounded-lg bg-accent-600 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-accent-700 disabled:cursor-not-allowed disabled:bg-ink-300"
        >
          {coding ? "Coding…" : "Assign ICD-10 codes"}
        </button>
      </div>
    </section>
  );
}
