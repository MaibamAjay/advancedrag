// Typed client for the backend. Relative /api URLs only, always with the session cookie.

export type Provider = "google" | "microsoft";

export interface User {
  id: string;
  email: string;
  display_name: string | null;
  has_password: boolean;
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
};

// SSO is a full-page redirect, not fetch.
export const ssoLoginUrl = (provider: Provider) => `/api/auth/oauth/${provider}/login`;

export const PROVIDER_LABELS: Record<Provider, string> = {
  google: "Google",
  microsoft: "Microsoft",
};
