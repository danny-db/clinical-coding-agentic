import type { PatientSummary } from "../api";

interface Props {
  patients: PatientSummary[];
  selectedId: string | null;
  onSelect: (patientId: string) => void;
  loading: boolean;
}

export default function PatientList({ patients, selectedId, onSelect, loading }: Props) {
  return (
    <section className="card flex min-h-0 flex-col overflow-hidden">
      <div className="flex items-center justify-between border-b border-line px-4 py-3">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-ink-500">
          Patients with recorded allergies
        </h2>
        {!loading && (
          <span className="tnum rounded-full bg-ground px-2 py-0.5 text-[11px] text-ink-500">
            {patients.length}
          </span>
        )}
      </div>

      <div className="scroll-thin min-h-0 flex-1 overflow-y-auto">
        {loading && (
          <ul className="space-y-2 p-3">
            {Array.from({ length: 6 }).map((_, i) => (
              <li key={i} className="h-14 animate-pulse rounded-lg bg-ground" />
            ))}
          </ul>
        )}

        {!loading && patients.length === 0 && (
          <p className="p-4 text-sm text-ink-500">
            No patients found. Run the Lakeflow pipeline
            <span className="font-mono text-xs"> clinical-coding-hl7-ingest </span>
            to populate the HL7 gold tables.
          </p>
        )}

        <ul className="divide-y divide-line">
          {patients.map((patient) => {
            const active = patient.patient_id === selectedId;
            return (
              <li key={patient.patient_id}>
                <button
                  type="button"
                  onClick={() => onSelect(patient.patient_id)}
                  aria-current={active}
                  className={`w-full px-4 py-3 text-left transition-colors ${
                    active ? "bg-accent-50" : "hover:bg-ground"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-sm font-medium text-ink-900">
                      {patient.patient_name || "Unnamed patient"}
                    </span>
                    <span
                      className={`tnum shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                        active
                          ? "bg-accent-600 text-white"
                          : "bg-ground text-ink-500"
                      }`}
                    >
                      {patient.allergy_count}
                    </span>
                  </div>
                  <div className="mt-0.5 truncate font-mono text-[10px] text-ink-300">
                    {patient.patient_id}
                  </div>
                  <div className="mt-1 truncate text-xs text-ink-500">
                    {patient.allergens.filter(Boolean).slice(0, 3).join(" · ")}
                  </div>
                </button>
              </li>
            );
          })}
        </ul>
      </div>
    </section>
  );
}
