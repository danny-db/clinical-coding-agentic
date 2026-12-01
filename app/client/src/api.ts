/** Typed client for the agent app's own API (served by agent_server/start_server.py). */

export interface AppConfig {
  catalog: string;
  schema: string;
  ai_search_index: string;
  genie_space_title: string;
  /** null until the setup job has created the Genie space. */
  genie_space_id: string | null;
  llm_endpoint: string;
}

export interface PatientSummary {
  patient_id: string;
  patient_name: string | null;
  allergy_count: number;
  allergens: string[];
}

export interface Al1Segment {
  set_id: string | null;
  allergen_type: string | null;
  allergen: string | null;
  severity: string | null;
  reaction: string | null;
  identification_date: string | null;
}

export interface PatientDetail {
  patient_id: string;
  patient_name: string | null;
  segments: Al1Segment[];
}

export interface CodedAllergy {
  allergy: string;
  severity: string | null;
  icd10_code: string | null;
  icd10_description: string | null;
  confidence: "high" | "medium" | "low";
  rationale: string;
  source_document: string | null;
}

export interface CodingResult {
  patient_id: string;
  allergies: CodedAllergy[];
  summary: string;
  /** Codes the agent proposed but that were not found in the retrieved reference text. */
  codes_withheld?: string[];
}

export interface TraceEvent {
  type: "trace";
  kind: "tool_call" | "tool_result" | "step";
  tool: string;
  detail: string;
}

export type CodingStreamEvent =
  | TraceEvent
  | { type: "result"; result: CodingResult }
  | { type: "error"; message: string }
  | { type: "done" };

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`${response.status} ${response.statusText}: ${body.slice(0, 300)}`);
  }
  return (await response.json()) as T;
}

export const fetchConfig = () => getJson<AppConfig>("/api/config");

export const fetchPatients = () =>
  getJson<{ patients: PatientSummary[] }>("/api/patients").then((r) => r.patients);

export const fetchPatientDetail = (patientId: string) =>
  getJson<PatientDetail>(`/api/patients/${encodeURIComponent(patientId)}`);

/**
 * Stream a coding run. The server sends Server-Sent Events, so this reads the
 * body incrementally rather than using EventSource (which cannot POST).
 */
export async function streamCoding(
  patientId: string,
  onEvent: (event: CodingStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/code-patient", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ patient_id: patientId }),
    signal,
  });

  if (!response.ok || !response.body) {
    const body = await response.text().catch(() => "");
    throw new Error(`${response.status} ${response.statusText}: ${body.slice(0, 300)}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE frames are separated by a blank line.
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      const line = frame.split("\n").find((l) => l.startsWith("data:"));
      if (!line) continue;
      try {
        onEvent(JSON.parse(line.slice(5).trim()) as CodingStreamEvent);
      } catch {
        // A partial or malformed frame must not abort the run.
      }
    }
  }
}
