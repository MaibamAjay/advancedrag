// Typed client for the backend. Relative /api URLs only, always with the session cookie.

export type Provider = "google" | "microsoft";

export interface User {
  id: string;
  email: string;
  display_name: string | null;
  has_password: boolean;
  is_admin: boolean;
  providers: Provider[];
  created_at: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly requestId: string | null;

  constructor(status: number, message: string, requestId: string | null) {
    super(message);
    this.status = status;
    this.requestId = requestId;
  }
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`/api${path}`, { ...init, headers, credentials: "include" });
  if (!response.ok) {
    let message = response.statusText || "Request failed";
    let requestId = response.headers.get("X-Request-ID");
    try {
      const body = (await response.json()) as { detail?: string; request_id?: string };
      message = body.detail ?? message;
      requestId = body.request_id ?? requestId;
    } catch {
      // not a JSON error body
    }
    throw new ApiError(response.status, message, requestId);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export type DocumentStatus = "queued" | "processing" | "ready" | "failed";

export interface DocumentInfo {
  id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  status: DocumentStatus;
  error: string | null;
  page_count: number | null;
  chunk_count: number | null;
  created_at: string;
  updated_at: string;
}

export interface Citation {
  number: number;
  document_id: string;
  filename: string;
  page_from: number | null;
  page_to: number | null;
  snippet: string;
  generated?: boolean; // from the AI-written overview, not the document's own words
}

export type GuardName = "prompt_validation" | "secrets" | "pii" | "prompt_injection" | "topical";

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  reranked: boolean;
  no_answer: boolean; // nothing was generated: no relevant source, or a guardrail blocked it
  guardrail?: { guard: GuardName; message: string } | null; // the check that blocked the question
  rewritten_question?: string | null; // an unclear question, as it was searched for
  masked_pii?: string[]; // personal data hidden from the language model, e.g. "PERSON"
  timings: { encode: number; search: number; generation: number };
}

/** Link to the cited file; PDF viewers jump to `#page=N`. */
export function citationHref(c: Citation): string {
  const page = c.page_from ? `#page=${c.page_from}` : "";
  return `/api/documents/${c.document_id}/file${page}`;
}

export function pagesLabel(c: Pick<Citation, "page_from" | "page_to">): string {
  if (c.page_from === null) return "";
  if (c.page_to === null || c.page_to === c.page_from) return `p. ${c.page_from}`;
  return `pp. ${c.page_from}–${c.page_to}`;
}

/** An answered question earlier in the conversation, so that follow-ups can be understood. */
export interface HistoryTurn {
  question: string;
  answer: string;
}

/**
 * Ask a question and stream the answer (Server-Sent Events over a POST response).
 * Calls onToken for each piece of text; resolves with the final response.
 */
export async function streamChat(
  question: string,
  onToken: (text: string) => void,
  signal?: AbortSignal,
  documentId?: string | null,
  history: HistoryTurn[] = [],
): Promise<ChatResponse> {
  const response = await fetch("/api/chat", {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({
      question,
      stream: true,
      ...(documentId ? { document_id: documentId } : {}),
      ...(history.length ? { history } : {}),
    }),
    signal,
  });
  if (!response.ok || !response.body) {
    let message = response.statusText || "Request failed";
    try {
      message = ((await response.json()) as { detail?: string }).detail ?? message;
    } catch {
      // not JSON
    }
    throw new ApiError(response.status, message, response.headers.get("X-Request-ID"));
  }

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      const payload = JSON.parse(data) as Record<string, unknown>;
      if (event === "token") onToken(payload.text as string);
      else if (event === "done") return payload as unknown as ChatResponse;
      else if (event === "error") {
        throw new ApiError(502, (payload.detail as string) ?? "Answer failed", null);
      }
    }
  }
  throw new ApiError(502, "The answer stream ended unexpectedly", null);
}

export type EvalMode = "offline" | "online";
export type EvalStage = "retriever" | "generator";

export interface ScorePoint {
  at: string;
  score: number;
}

export interface MetricResult {
  key: string;
  label: string;
  stage: EvalStage;
  deepeval_metric: string | null; // null: computed without DeepEval
  description: string;
  higher_is_better: boolean;
  score: number | null;
  measured_at: string | null;
  history: ScorePoint[]; // oldest first
}

export interface ModeResult {
  mode: EvalMode;
  description: string;
  enabled: boolean;
  last_run_at: string | null;
  sample_count: number;
  metrics: MetricResult[];
}

export type EvalRunStatus = "queued" | "running" | "succeeded" | "stopped" | "failed";

export interface Fraction {
  count: number;
  total: number;
}

export interface RunSummary {
  hit_rate: number | null;
  metrics: Record<string, { mean: number | null; n: number }>;
  correct_refusals: Fraction | null; // unanswerable cases given the no-answer reply
  false_refusals: Fraction | null; // answerable cases given the no-answer reply
  metric_errors: number;
}

export interface EvalRun {
  id: string;
  status: EvalRunStatus;
  categories: string[] | null; // null: the whole golden set
  judge_model: string | null;
  max_calls: number;
  cases_total: number;
  cases_done: number;
  chat_calls: number;
  judge_calls: number;
  summary: RunSummary | null;
  error: string | null;
  imported: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface GoldenCategory {
  name: string;
  cases: number;
  answerable: number;
}

export interface OfflineControl {
  available: boolean; // the evaluator service is running
  categories: GoldenCategory[];
  judge_calls_per_case: number;
  judge_model: string | null;
  max_calls_per_run: number;
  daily_call_cap: number;
  calls_today: number;
  runs: EvalRun[]; // newest first
}

export interface EvaluationsResponse {
  library: string;
  modes: ModeResult[];
  offline: OfflineControl;
}

export interface Credit {
  used: number;
  limit: number;
  remaining: number;
}

/** The signed-in user's language model use in the chat. */
export interface Usage {
  minute_tokens: Credit;
  minute_requests: Credit;
  hour_requests: Credit;
  hour_tokens: number;
  today_tokens: number; // since midnight Pacific time
}

export const ACCEPTED_EXTENSIONS = [".pdf", ".docx", ".pptx", ".html", ".htm", ".md", ".markdown", ".txt"];

export const api = {
  me: () => apiFetch<User>("/auth/me"),
  providers: () => apiFetch<{ providers: Provider[] }>("/auth/providers"),
  register: (email: string, password: string, displayName?: string) =>
    apiFetch<User>("/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password, display_name: displayName || null }),
    }),
  login: (email: string, password: string) =>
    apiFetch<User>("/auth/login", { method: "POST", body: JSON.stringify({ email, password }) }),
  logout: () => apiFetch<void>("/auth/logout", { method: "POST" }),
  listDocuments: () => apiFetch<{ documents: DocumentInfo[] }>("/documents"),
  uploadDocument: (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return apiFetch<DocumentInfo>("/documents", { method: "POST", body });
  },
  deleteDocument: (id: string) => apiFetch<void>(`/documents/${id}`, { method: "DELETE" }),
  usage: () => apiFetch<Usage>("/usage"),
  evaluations: () => apiFetch<EvaluationsResponse>("/admin/evaluations"),
  startOfflineRun: (categories: string[] | null) =>
    apiFetch<EvalRun>("/admin/evaluations/offline/runs", {
      method: "POST",
      body: JSON.stringify({ categories }),
    }),
  resumeEvalRun: (id: string) =>
    apiFetch<EvalRun>(`/admin/evaluations/offline/runs/${id}/resume`, { method: "POST" }),
};

// SSO is a full-page redirect, not fetch.
export const ssoLoginUrl = (provider: Provider) => `/api/auth/oauth/${provider}/login`;

export const PROVIDER_LABELS: Record<Provider, string> = {
  google: "Google",
  microsoft: "Microsoft",
};
