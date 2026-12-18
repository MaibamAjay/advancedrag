import { FormEvent, ReactNode, useRef, useState } from "react";
import { ApiError, ChatResponse, Citation, citationHref, pagesLabel, streamChat } from "../api";

interface Turn {
  id: number;
  question: string;
  answer: string;
  response: ChatResponse | null;
  error: string | null;
}

/** Turn "[2]" markers into links to the matching citation. */
export function renderAnswer(text: string, turnId: number, citations: Citation[]): ReactNode[] {
  const known = new Set(citations.map((c) => c.number));
  return text.split(/(\[\d+\])/g).map((part, i) => {
    const match = /^\[(\d+)\]$/.exec(part);
    if (match && known.has(Number(match[1]))) {
      return (
        <a key={i} className="cite-marker" href={`#cite-${turnId}-${match[1]}`}>
          {match[1]}
        </a>
      );
    }
    return <span key={i}>{part}</span>;
  });
}

export function Citations({ turnId, citations }: { turnId: number; citations: Citation[] }) {
  if (citations.length === 0) return null;
  return (
    <ol className="citations">
      {citations.map((c) => (
        <li key={c.number} id={`cite-${turnId}-${c.number}`} value={c.number}>
          <a href={citationHref(c)} target="_blank" rel="noreferrer">
            {c.filename}
          </a>
          {pagesLabel(c) && <span className="hint"> · {pagesLabel(c)}</span>}
          <div className="snippet">{c.snippet}</div>
        </li>
      ))}
    </ol>
  );
}

export default function Chat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const nextId = useRef(1);

  function update(id: number, patch: (t: Turn) => Partial<Turn>) {
    setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...patch(t) } : t)));
  }

  async function ask(event: FormEvent) {
    event.preventDefault();
    const text = question.trim();
    if (!text || busy) return;
    const id = nextId.current++;
    setTurns((all) => [...all, { id, question: text, answer: "", response: null, error: null }]);
    setQuestion("");
    setBusy(true);
    try {
      const response = await streamChat(text, (token) =>
        update(id, (t) => ({ answer: t.answer + token })),
      );
      update(id, () => ({ answer: response.answer, response }));
    } catch (err) {
      update(id, () => ({
        error: err instanceof ApiError ? err.message : "Something went wrong. Please try again.",
      }));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      <h2>Ask your documents</h2>
      {turns.length === 0 && (
        <p className="hint">Answers come only from your uploaded documents, with numbered sources.</p>
      )}
      <div className="turns">
        {turns.map((t) => (
          <article key={t.id} className="turn">
            <p className="question">{t.question}</p>
            <div className={`answer${t.response?.no_answer ? " no-answer" : ""}`}>
              {t.answer ? renderAnswer(t.answer, t.id, t.response?.citations ?? []) : !t.error && "…"}
            </div>
            {t.error && (
              <p className="error" role="alert">
                {t.error}
              </p>
            )}
            {t.response && <Citations turnId={t.id} citations={t.response.citations} />}
          </article>
        ))}
      </div>
      <form className="ask" onSubmit={ask}>
        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
          placeholder="Ask a question about your documents…"
          maxLength={2000}
          rows={2}
        />
        <button type="submit" disabled={busy || !question.trim()}>
          {busy ? "Answering…" : "Ask"}
        </button>
      </form>
    </section>
  );
}
