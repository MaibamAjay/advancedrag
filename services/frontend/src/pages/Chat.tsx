import { FormEvent, ReactNode, useEffect, useRef, useState } from "react";
import {
  api,
  ApiError,
  ChatResponse,
  Citation,
  citationHref,
  DocumentInfo,
  DocumentStatus,
  pagesLabel,
  GuardName,
  streamChat,
} from "../api";
import { BRAND } from "../brand";
import { Icon } from "../icons";
import { formatSize } from "./Documents";
import { UsageNote, useUsage } from "./Usage";

interface Turn {
  id: number;
  question: string;
  documentId: string | null;
  documentName: string | null;
  answer: string;
  response: ChatResponse | null;
  error: string | null;
}

const SIDEBAR_STATUS: Record<DocumentStatus, string> = {
  queued: "Queued",
  processing: "Processing",
  ready: "Indexed",
  failed: "Failed",
};

// Sent with a question so that a follow-up ("and abroad?") can be understood. Not stored.
const HISTORY_TURNS = 3;
const HISTORY_ANSWER_CHARS = 800;

const GUARD_STATUS: Record<GuardName, string> = {
  prompt_validation: "Check your question",
  secrets: "Password or key blocked",
  pii: "Personal data blocked",
  prompt_injection: "Blocked",
  topical: "Off topic",
};

const PII_LABELS: Record<string, string> = {
  PERSON: "names",
  EMAIL_ADDRESS: "email addresses",
  PHONE_NUMBER: "phone numbers",
};

/** Turn "[2]" markers into links to the matching citation (shown in the references panel). */
export function renderAnswer(
  text: string,
  turnId: number,
  citations: Citation[],
  onCite?: (turnId: number, number: number) => void,
): ReactNode[] {
  const known = new Set(citations.map((c) => c.number));
  return text.split(/(\[\d+\])/g).map((part, i) => {
    const match = /^\[(\d+)\]$/.exec(part);
    if (match && known.has(Number(match[1]))) {
      return (
        <a
          key={i}
          className="cite-marker"
          href={`#cite-${turnId}-${match[1]}`}
          onClick={(e) => {
            if (!onCite) return;
            e.preventDefault();
            onCite(turnId, Number(match[1]));
          }}
        >
          {match[1]}
        </a>
      );
    }
    return <span key={i}>{part}</span>;
  });
}

export function Citations({
  turnId,
  citations,
  focused = null,
}: {
  turnId: number;
  citations: Citation[];
  focused?: number | null;
}) {
  if (citations.length === 0) return null;
  return (
    <ol className="citations">
      {citations.map((c) => (
        <li
          key={c.number}
          id={`cite-${turnId}-${c.number}`}
          value={c.number}
          className={c.number === focused ? "focused" : undefined}
        >
          <span className="citation-number">[{c.number}]</span>
          <div className="citation-body">
            <a href={citationHref(c)} target="_blank" rel="noreferrer">
              {c.filename}
            </a>
            {c.generated && <span className="hint"> · AI-written overview</span>}
            {pagesLabel(c) && <span className="hint"> · {pagesLabel(c)}</span>}
            <div className="snippet">{c.snippet}</div>
          </div>
        </li>
      ))}
    </ol>
  );
}

function pageCount(doc: DocumentInfo): string | null {
  return doc.page_count ? `${doc.page_count} ${doc.page_count === 1 ? "page" : "pages"}` : null;
}

function answerStatus(t: Turn): string {
  if (t.error) return "Failed";
  if (!t.response) return "Answering…";
  if (t.response.guardrail) return GUARD_STATUS[t.response.guardrail.guard];
  if (t.response.no_answer) return "Not in your documents";
  const n = t.response.citations.length;
  if (n === 0) return "No sources";
  return `${n} ${n === 1 ? "source" : "sources"}`;
}

interface Props {
  /** All of the user's documents, any status. */
  documents: DocumentInfo[];
  /** Ask the parent to reload the list (after a delete). */
  onDocumentsChanged: () => void;
}

export default function Chat({ documents, onDocumentsChanged }: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [documentId, setDocumentId] = useState("");
  const [busy, setBusy] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  // The answer whose sources the references panel shows (default: the latest one).
  const [activeTurnId, setActiveTurnId] = useState<number | null>(null);
  const [focusedCite, setFocusedCite] = useState<number | null>(null);
  const { usage, refresh: refreshUsage } = useUsage();
  const nextId = useRef(1);
  const threadRef = useRef<HTMLDivElement>(null);
  const questionRef = useRef<HTMLTextAreaElement>(null);

  const ready = documents.filter((d) => d.status === "ready");
  // Questions go to the one document the user picked in the documents panel. Nothing is
  // picked by default, and a picked document that is deleted unlocks nothing until the next pick.
  const selected = ready.find((d) => d.id === documentId) ?? null;

  const shown = turns.find((t) => t.id === activeTurnId) ?? turns.at(-1) ?? null;
  const references = shown?.response?.citations ?? [];

  // Keep the newest message in view while an answer streams in.
  useEffect(() => {
    const thread = threadRef.current;
    if (thread && turns.length > 0) thread.scrollTop = thread.scrollHeight;
  }, [turns]);

  function update(id: number, patch: (t: Turn) => Partial<Turn>) {
    setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...patch(t) } : t)));
  }

  async function ask(event: FormEvent) {
    event.preventDefault();
    const text = question.trim();
    if (!text || busy || !selected) return;
    const id = nextId.current++;
    const turn = {
      id,
      question: text,
      documentId: selected.id,
      documentName: selected.filename,
      answer: "",
      response: null,
      error: null,
    };
    const history = turns
      .filter((t) => t.documentId === selected.id && t.response && !t.response.no_answer)
      .slice(-HISTORY_TURNS)
      .map((t) => ({ question: t.question, answer: t.answer.slice(0, HISTORY_ANSWER_CHARS) }));
    setTurns((all) => [...all, turn]);
    setActiveTurnId(id);
    setFocusedCite(null);
    setQuestion("");
    setBusy(true);
    try {
      const response = await streamChat(
        text,
        (token) => update(id, (t) => ({ answer: t.answer + token })),
        undefined,
        selected.id,
        history,
      );
      update(id, () => ({ answer: response.answer, response }));
    } catch (err) {
      update(id, () => ({
        error: err instanceof ApiError ? err.message : "Something went wrong. Please try again.",
      }));
    } finally {
      setBusy(false);
      refreshUsage();
    }
  }

  function showSources(turnId: number, number: number | null = null) {
    setActiveTurnId(turnId);
    setFocusedCite(number);
    if (number !== null) {
      // After the panel re-renders with this answer's sources.
      window.requestAnimationFrame(() =>
        document.getElementById(`cite-${turnId}-${number}`)?.scrollIntoView({ block: "nearest" }),
      );
    }
  }

  function pick(doc: DocumentInfo) {
    setDocumentId(doc.id);
    questionRef.current?.focus();
  }

  async function remove(doc: DocumentInfo) {
    if (!window.confirm(`Delete "${doc.filename}"? Its content will no longer be searchable.`)) return;
    setDeleteError(null);
    try {
      await api.deleteDocument(doc.id);
    } catch (err) {
      setDeleteError(err instanceof ApiError ? err.message : "Delete failed");
    }
    onDocumentsChanged();
  }

  return (
    <div className="workspace">
      <aside className="panel workspace-history" aria-label="Chat history">
        <div className="panel-head">
          <h2 className="panel-title">Chat history</h2>
          <button
            type="button"
            className="app-btn-secondary panel-action"
            disabled={busy || turns.length === 0}
            onClick={() => {
              setTurns([]);
              setActiveTurnId(null);
              setFocusedCite(null);
              setQuestion("");
              questionRef.current?.focus();
            }}
          >
            <Icon name="plus" className="app-icon" />
            <span>New chat</span>
          </button>
        </div>
        <div className="panel-empty">
          <Icon name="history" className="app-icon app-accent" />
          <p className="app-mono">Saved chats are coming soon.</p>
          <p className="app-muted">For now, a conversation lasts until you reload the page or start a new chat.</p>
        </div>
      </aside>

      <section className="workspace-center">
        <div className="workspace-heading">
          <h1 className="app-headline">Ask your documents</h1>
          <p className="app-muted">Answers come only from your uploaded documents, with numbered sources.</p>
        </div>

        <div className="conversation">
          <div className="thread" ref={threadRef}>
            {turns.length === 0 && (
              <p className="thread-empty app-muted">
                {ready.length === 0
                  ? "Upload a document on the Documents tab to start asking questions."
                  : !selected
                    ? "Pick a document from the list on the right to start asking."
                    : "Ask a question below. Each answer lists the pages it came from."}
              </p>
            )}
            {turns.map((t) => (
              <div key={t.id} className="thread-turn">
                <div className="bubble">
                  <p>{t.question}</p>
                </div>
                <article
                  className={`reply${t.id === shown?.id && references.length > 0 ? " active" : ""}`}
                  aria-busy={!t.response && !t.error}
                >
                  <header className="reply-head">
                    <span className="reply-author">{BRAND}</span>
                    {t.response && t.response.citations.length > 0 ? (
                      <button
                        type="button"
                        className="reply-sources app-mono app-accent"
                        aria-pressed={t.id === shown?.id}
                        title="Show the references for this answer"
                        onClick={() => showSources(t.id)}
                      >
                        {answerStatus(t)}
                      </button>
                    ) : (
                      <span className="app-mono">{answerStatus(t)}</span>
                    )}
                  </header>
                  {t.documentName && <p className="app-mono">Asked about {t.documentName}</p>}
                  <div className={`answer${t.response?.no_answer ? " no-answer" : ""}`}>
                    {t.answer
                      ? renderAnswer(t.answer, t.id, t.response?.citations ?? [], showSources)
                      : !t.error && "…"}
                  </div>
                  {t.response?.rewritten_question && (
                    <p className="app-muted">Searched for: {t.response.rewritten_question}</p>
                  )}
                  {!!t.response?.masked_pii?.length && (
                    <p className="app-muted">
                      Hidden from the language model: {t.response.masked_pii.map((e) => PII_LABELS[e] ?? e).join(", ")}.
                    </p>
                  )}
                  {t.error && (
                    <p className="app-error" role="alert">
                      {t.error}
                    </p>
                  )}
                </article>
              </div>
            ))}
          </div>

          <form className="composer" onSubmit={ask}>
            <label htmlFor="question" className="sr-only">
              Ask a question about your documents
            </label>
            <textarea
              id="question"
              ref={questionRef}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  e.currentTarget.form?.requestSubmit();
                }
              }}
              disabled={!selected}
              placeholder={
                selected
                  ? `Ask a question about ${selected.filename}…`
                  : ready.length > 0
                    ? "Pick a document on the right to start asking."
                    : "Upload a document to start asking questions."
              }
              maxLength={2000}
              rows={4}
            />
            <div className="composer-bar">
              <span className="composer-note">
                <Icon name="shield" className="app-icon app-accent" />
                <span className="app-mono">Answers only from your documents · Numbered citations</span>
              </span>
              <button type="submit" className="app-btn-primary" disabled={busy || !selected || !question.trim()}>
                <Icon name="arrow-up" className="app-icon" />
                <span>{busy ? "Answering…" : "Ask"}</span>
              </button>
            </div>
            <UsageNote usage={usage} />
          </form>
        </div>
      </section>

      <aside className="panel workspace-refs" aria-label="References">
        <div className="panel-head">
          <h2 className="panel-title">References</h2>
          {references.length > 0 && (
            <span className="app-chip">
              {references.length} {references.length === 1 ? "source" : "sources"}
            </span>
          )}
        </div>
        {shown && references.length > 0 ? (
          <>
            <p className="panel-hint refs-for" title={shown.question}>
              For: {shown.question}
            </p>
            <Citations turnId={shown.id} citations={references} focused={focusedCite} />
          </>
        ) : (
          <div className="panel-empty">
            <Icon name="quote" className="app-icon app-accent" />
            <p className="app-mono">No references yet.</p>
            <p className="app-muted">
              The documents and pages behind each answer appear here. Click an answer's source count to see its
              references.
            </p>
          </div>
        )}
      </aside>

      <aside className="panel workspace-docs" aria-label="Uploaded documents">
        <div className="panel-head">
          <h2 className="panel-title">Documents</h2>
          <span className="app-chip">
            {documents.length} {documents.length === 1 ? "file" : "files"}
          </span>
        </div>
        {ready.length > 0 && <p className="panel-hint">Pick the document to ask about.</p>}
        {deleteError && (
          <p className="app-error" role="alert">
            {deleteError}
          </p>
        )}
        {documents.length === 0 ? (
          <p className="app-muted">No documents yet. Upload them on the Documents tab.</p>
        ) : (
          <ul className="doc-list">
            {documents.map((d) => {
              const meta = [pageCount(d), formatSize(d.size_bytes)].filter(Boolean).join(" · ");
              return (
                <li key={d.id} className={`doc-row${d.id === selected?.id ? " selected" : ""}`}>
                  <button
                    type="button"
                    className="doc-item"
                    disabled={d.status !== "ready"}
                    aria-pressed={d.id === selected?.id}
                    title={d.status === "ready" ? `Ask about ${d.filename}` : (d.error ?? undefined)}
                    onClick={() => pick(d)}
                  >
                    <span className="doc-item-top">
                      <span className="doc-name">{d.filename}</span>
                      <span className={`app-mono doc-status doc-status-${d.status}`}>{SIDEBAR_STATUS[d.status]}</span>
                    </span>
                    <span className="app-mono">{meta}</span>
                  </button>
                  <button
                    type="button"
                    className="doc-delete"
                    aria-label={`Delete ${d.filename}`}
                    onClick={() => void remove(d)}
                  >
                    <Icon name="trash" className="app-icon" />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </aside>
    </div>
  );
}
