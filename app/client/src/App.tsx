import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchConfig,
  fetchPatientDetail,
  fetchPatients,
  streamCoding,
  type AppConfig,
  type CodingResult,
  type PatientDetail,
  type PatientSummary,
  type TraceEvent,
} from "./api";
import CodeCard from "./components/CodeCard";
import Header from "./components/Header";
import PatientList from "./components/PatientList";
import SegmentPanel from "./components/SegmentPanel";
import TraceRail from "./components/TraceRail";

export default function App() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [patients, setPatients] = useState<PatientSummary[]>([]);
  const [patientsLoading, setPatientsLoading] = useState(true);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<PatientDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const [coding, setCoding] = useState(false);
  const [trace, setTrace] = useState<TraceEvent[]>([]);
  const [result, setResult] = useState<CodingResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  // Config is informational; a failure here must not stop the app from working.
  useEffect(() => {
    fetchConfig()
      .then(setConfig)
      .catch(() => setConfig(null));
  }, []);

  useEffect(() => {
    let cancelled = false;
    setPatientsLoading(true);
    fetchPatients()
      .then((rows) => {
        if (cancelled) return;
        setPatients(rows);
        setSelectedId((current) => current ?? rows[0]?.patient_id ?? null);
      })
      .catch((e: Error) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setPatientsLoading(false));
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    let cancelled = false;
    setDetailLoading(true);
    setResult(null);
    setTrace([]);
    setError(null);
    fetchPatientDetail(selectedId)
      .then((d) => !cancelled && setDetail(d))
      .catch((e: Error) => {
        if (cancelled) return;
        setDetail(null);
        setError(e.message);
      })
      .finally(() => !cancelled && setDetailLoading(false));
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  // Abort any in-flight coding run when the component unmounts.
  useEffect(() => () => abortRef.current?.abort(), []);

  const runCoding = useCallback(async () => {
    if (!selectedId) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setCoding(true);
    setTrace([]);
    setResult(null);
    setError(null);

    try {
      await streamCoding(
        selectedId,
        (event) => {
          switch (event.type) {
            case "trace":
              setTrace((prev) => [...prev, event]);
              break;
            case "result":
              setResult(event.result);
              break;
            case "error":
              setError(event.message);
              break;
            case "done":
              break;
          }
        },
        controller.signal,
      );
    } catch (e) {
      if ((e as Error).name !== "AbortError") setError((e as Error).message);
    } finally {
      setCoding(false);
    }
  }, [selectedId]);

  return (
    <div className="flex h-screen flex-col">
      <Header config={config} />

      <main className="grid min-h-0 flex-1 gap-4 p-4 lg:grid-cols-[300px_minmax(0,1fr)_300px]">
        {/* Left: patient selection and the raw HL7 facts */}
        <div className="grid min-h-0 grid-rows-[minmax(0,3fr)_minmax(0,4fr)] gap-4">
          <PatientList
            patients={patients}
            selectedId={selectedId}
            onSelect={setSelectedId}
            loading={patientsLoading}
          />
          <SegmentPanel
            detail={detail}
            loading={detailLoading}
            onCode={runCoding}
            coding={coding}
          />
        </div>

        {/* Centre: the coding workspace */}
        <section className="card flex min-h-0 flex-col overflow-hidden">
          <div className="flex items-center justify-between border-b border-line px-5 py-3">
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-ink-500">
              Coding workspace
            </h2>
            {result && (
              <span className="tnum text-[11px] text-ink-500">
                {result.allergies.length} allergen
                {result.allergies.length === 1 ? "" : "s"} coded
              </span>
            )}
          </div>

          <div className="scroll-thin min-h-0 flex-1 overflow-y-auto p-5">
            {error && (
              <div
                role="alert"
                className="mb-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800"
              >
                <div className="font-semibold">Something went wrong</div>
                <p className="mt-1 break-words font-mono text-[11px]">{error}</p>
              </div>
            )}

            {result?.summary && (
              <div className="mb-4 rounded-lg border border-accent-100 bg-accent-50 p-3.5">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-accent-700">
                  Coder summary
                </div>
                <p className="mt-1 text-sm leading-relaxed text-ink-700">{result.summary}</p>
              </div>
            )}

            {result && (
              <div className="space-y-3">
                {result.allergies.map((coded, i) => (
                  <CodeCard key={`${coded.allergy}-${i}`} coded={coded} />
                ))}
              </div>
            )}

            {!result && !error && (
              <div className="flex h-full flex-col items-center justify-center text-center">
                {coding ? (
                  <>
                    <div className="animate-pulse-dot mb-3 h-2.5 w-2.5 rounded-full bg-accent-500" />
                    <p className="text-sm font-medium text-ink-700">
                      Reading the record and searching the ICD-10 reference…
                    </p>
                    <p className="mt-1 text-xs text-ink-500">
                      Follow along in the agent trace on the right.
                    </p>
                  </>
                ) : (
                  <>
                    <div className="mb-3 text-3xl text-ink-300" aria-hidden>
                      ⊕
                    </div>
                    <p className="max-w-sm text-sm text-ink-500">
                      Pick a patient, then <strong className="text-ink-700">Assign ICD-10 codes</strong>.
                      The agent reads their HL7 allergy segments through Genie and grounds
                      each code in the ICD-10-AM reference text via AI Search.
                    </p>
                  </>
                )}
              </div>
            )}
          </div>
        </section>

        {/* Right: what the agent actually did */}
        <TraceRail events={trace} running={coding} />
      </main>

      <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-line bg-surface px-6 py-2.5 text-[11px] text-ink-500">
        <span>
          Agent hosted on Databricks Apps &middot; MLflow <code className="font-mono">AgentServer</code> at{" "}
          <code className="font-mono">/invocations</code>
        </span>
        <span>Decision support only — every code requires review by a qualified coder.</span>
      </footer>
    </div>
  );
}
