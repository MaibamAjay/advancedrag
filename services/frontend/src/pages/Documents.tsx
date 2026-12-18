import { DragEvent, useCallback, useEffect, useRef, useState } from "react";
import { ACCEPTED_EXTENSIONS, api, ApiError, DocumentInfo, DocumentStatus } from "../api";

const POLL_MS = 3000;

const STATUS_LABELS: Record<DocumentStatus, string> = {
  queued: "Queued",
  processing: "Processing…",
  ready: "Ready",
  failed: "Failed",
};

export function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function details(doc: DocumentInfo): string {
  if (doc.status !== "ready") return "";
  const parts = [];
  if (doc.page_count) parts.push(`${doc.page_count} page${doc.page_count === 1 ? "" : "s"}`);
  if (doc.chunk_count !== null) parts.push(`${doc.chunk_count} chunks`);
  return parts.join(" · ");
}

export function StatusBadge({ status }: { status: DocumentStatus }) {
  return <span className={`badge badge-${status}`}>{STATUS_LABELS[status]}</span>;
}

export default function Documents() {
  const [documents, setDocuments] = useState<DocumentInfo[] | null>(null);
  const [messages, setMessages] = useState<string[]>([]);
  const [uploading, setUploading] = useState(0);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      setDocuments((await api.listDocuments()).documents);
    } catch {
      // keep the last list; the next poll retries
    }
  }, []);

  // Poll every 3 s while anything is still queued or processing.
  const busy = documents?.some((d) => d.status === "queued" || d.status === "processing") ?? false;
  // Initial load: state is set in the promise callback, not synchronously in the effect.
  useEffect(() => {
    let active = true;
    api
      .listDocuments()
      .then((r) => active && setDocuments(r.documents))
      .catch(() => active && setDocuments([]));
    return () => {
      active = false;
    };
  }, []);
  useEffect(() => {
    if (!busy && uploading === 0) return;
    const timer = window.setInterval(() => void refresh(), POLL_MS);
    return () => window.clearInterval(timer);
  }, [busy, uploading, refresh]);

  async function uploadFiles(files: FileList | File[]) {
    const list = Array.from(files);
    if (list.length === 0) return;
    setMessages([]);
    setUploading((n) => n + list.length);
    for (const file of list) {
      try {
        await api.uploadDocument(file);
      } catch (err) {
        const reason = err instanceof ApiError ? err.message : "Upload failed";
        setMessages((m) => [...m, `${file.name}: ${reason}`]);
      } finally {
        setUploading((n) => n - 1);
        void refresh();
      }
    }
  }

  async function remove(doc: DocumentInfo) {
    if (!window.confirm(`Delete "${doc.filename}"? Its content will no longer be searchable.`)) return;
    try {
      await api.deleteDocument(doc.id);
    } catch (err) {
      setMessages([err instanceof ApiError ? err.message : "Delete failed"]);
    }
    void refresh();
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    void uploadFiles(event.dataTransfer.files);
  }

  return (
    <section>
      <h2>Documents</h2>
      <div
        className={`dropzone${dragging ? " dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
      >
        <p>
          <strong>Drop files here</strong> or click to choose
        </p>
        <p className="hint">PDF, Word, PowerPoint, HTML, Markdown or text · up to 50 MB</p>
        {uploading > 0 && <p>Uploading {uploading} file(s)…</p>}
        <input
          ref={inputRef}
          type="file"
          multiple
          hidden
          accept={ACCEPTED_EXTENSIONS.join(",")}
          onChange={(e) => {
            if (e.target.files) void uploadFiles(e.target.files);
            e.target.value = "";
          }}
        />
      </div>

      {messages.map((m) => (
        <p key={m} className="error" role="alert">
          {m}
        </p>
      ))}

      {documents === null ? (
        <p>Loading…</p>
      ) : documents.length === 0 ? (
        <p className="hint">No documents yet.</p>
      ) : (
        <table className="documents">
          <thead>
            <tr>
              <th>Name</th>
              <th>Size</th>
              <th>Status</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {documents.map((doc) => (
              <tr key={doc.id}>
                <td>
                  {doc.filename}
                  {doc.status === "failed" && doc.error && <div className="error-text">{doc.error}</div>}
                  {doc.status === "ready" && <div className="hint">{details(doc)}</div>}
                </td>
                <td>{formatSize(doc.size_bytes)}</td>
                <td>
                  <StatusBadge status={doc.status} />
                </td>
                <td>
                  <button type="button" className="link" onClick={() => void remove(doc)}>
                    Delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}
