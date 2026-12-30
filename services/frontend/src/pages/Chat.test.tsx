import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api, Citation, DocumentInfo } from "../api";
import Chat, { Citations, renderAnswer } from "./Chat";

const credit = (used: number, limit: number) => ({ used, limit, remaining: limit - used });

beforeEach(() => {
  let calls = 0; // the usage as it is after each answer
  vi.spyOn(api, "usage").mockImplementation(async () => ({
    minute_tokens: credit(calls * 600, 100_000),
    minute_requests: credit(calls, 7),
    hour_requests: credit(calls++, 20),
    hour_tokens: 0,
    today_tokens: 0,
  }));
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const citations: Citation[] = [
  {
    number: 1,
    document_id: "doc-a",
    filename: "handbook.pdf",
    page_from: 3,
    page_to: 4,
    snippet: "Every employee receives twenty five days of leave.",
  },
  {
    number: 2,
    document_id: "doc-b",
    filename: "notes.md",
    page_from: null,
    page_to: null,
    snippet: "Plain notes.",
  },
];

describe("Citations", () => {
  it("renders the filename, pages and a link that opens the cited page", () => {
    render(<Citations turnId={7} citations={citations} />);

    const link = screen.getByRole("link", { name: "handbook.pdf" });
    expect(link.getAttribute("href")).toBe("/api/documents/doc-a/file#page=3");
    expect(link.getAttribute("target")).toBe("_blank");
    expect(screen.getByText("· pp. 3–4")).toBeTruthy();
    expect(screen.getByText("Every employee receives twenty five days of leave.")).toBeTruthy();

    // No page numbers for documents without pages.
    expect(screen.getByRole("link", { name: "notes.md" }).getAttribute("href")).toBe(
      "/api/documents/doc-b/file",
    );
    const items = screen.getAllByRole("listitem");
    expect(items[0].id).toBe("cite-7-1");
    expect(items[1].textContent).not.toContain("p.");
  });

  it("turns known [n] markers into links and leaves unknown ones as text", () => {
    render(<p>{renderAnswer("Twenty five days [1]. Unknown [9].", 7, citations)}</p>);
    const marker = screen.getByRole("link", { name: "1" });
    expect(marker.getAttribute("href")).toBe("#cite-7-1");
    expect(screen.queryByRole("link", { name: "9" })).toBeNull();
    expect(screen.getByText(/\[9\]/)).toBeTruthy();
  });
});

function doc(
  id: string,
  filename: string,
  page_count: number | null,
  status: DocumentInfo["status"] = "ready",
): DocumentInfo {
  return {
    id,
    filename,
    content_type: "application/pdf",
    size_bytes: 1000,
    status,
    error: null,
    page_count,
    chunk_count: 3,
    created_at: "2026-12-18T00:00:00Z",
    updated_at: "2026-12-18T00:00:00Z",
  };
}

describe("Chat", () => {
  it("locks the question box until a document is picked, then asks that document", async () => {
    const done = { answer: "Thirty days [1].", citations: [citations[0]], reranked: false, no_answer: false };
    const fetchMock = vi.fn(
      async () =>
        new Response(`event: token\ndata: {"text": "Thirty days [1]."}\n\nevent: done\ndata: ${JSON.stringify(done)}\n\n`),
    );
    vi.stubGlobal("fetch", fetchMock);
    render(
      <Chat
        documents={[doc("doc-a", "handbook.pdf", 12), doc("doc-b", "notes.md", null), doc("doc-c", "new.pdf", null, "processing")]}
        onDocumentsChanged={() => {}}
      />,
    );

    // No dropdown and no default: the box stays locked until a document is picked in the panel.
    expect(screen.queryByRole("combobox")).toBeNull();
    const box = screen.getByLabelText("Ask a question about your documents") as HTMLTextAreaElement;
    expect(box.disabled).toBe(true);
    expect(box.getAttribute("placeholder")).toBe("Pick a document on the right to start asking.");
    expect(screen.getByRole("button", { name: /^handbook\.pdf/ }).getAttribute("aria-pressed")).toBe("false");

    fireEvent.click(screen.getByRole("button", { name: /^handbook\.pdf/ }));
    expect(box.disabled).toBe(false);
    expect(box.getAttribute("placeholder")).toBe("Ask a question about handbook.pdf…");
    fireEvent.change(box, { target: { value: "Refund window?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByRole("button", { name: "1 source" })).toBeTruthy();
    expect(await screen.findByText(/99,400 tokens and 6 AI requests this minute · 19 AI requests/)).toBeTruthy();
    // The sources sit in the references panel, not under the answer.
    const refs = screen.getByRole("complementary", { name: "References" });
    expect(refs.textContent).toContain("For: Refund window?");
    const source = within(refs).getByRole("link", { name: "handbook.pdf" });
    expect(source.getAttribute("href")).toBe("/api/documents/doc-a/file#page=3");
    expect(within(screen.getByRole("article")).queryByRole("link", { name: "handbook.pdf" })).toBeNull();
    // Clicking a [1] marker focuses that reference.
    fireEvent.click(screen.getByRole("link", { name: "1" }));
    expect(refs.querySelector("li.focused")?.id).toBe("cite-1-1");
    expect(JSON.parse((fetchMock.mock.calls as unknown as [string, RequestInit][])[0][1].body as string)).toEqual({
      question: "Refund window?",
      stream: true,
      document_id: "doc-a",
    });

    fireEvent.click(screen.getByRole("button", { name: /^notes\.md/ }));
    expect(box.getAttribute("placeholder")).toBe("Ask a question about notes.md…");
    fireEvent.change(box, { target: { value: "Leave days?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("Asked about notes.md")).toBeTruthy();
    expect(JSON.parse((fetchMock.mock.calls as unknown as [string, RequestInit][])[1][1].body as string)).toMatchObject({
      document_id: "doc-b",
    });
  });

  it("shows why a question was blocked, and what was hidden from the model", async () => {
    const base = { citations: [], reranked: false, timings: { encode: 0, search: 0, generation: 0 } };
    const message = "Please ask a full question.";
    const replies = [
      { ...base, answer: message, no_answer: true, guardrail: { guard: "prompt_validation", message }, masked_pii: [] },
      { ...base, answer: "In May.", no_answer: false, guardrail: null, masked_pii: ["PERSON", "EMAIL_ADDRESS"] },
      {
        ...base,
        answer: "A lease [1].",
        no_answer: false,
        rewritten_question: "What is the lease agreement about?",
        citations: [
          { number: 1, document_id: "doc-a", filename: "lease.pdf", page_from: null, page_to: null, snippet: "Summary: a lease", generated: true },
        ],
      },
    ];
    const fetchMock = vi.fn(async () => new Response(`event: done\ndata: ${JSON.stringify(replies.shift())}\n\n`));
    vi.stubGlobal("fetch", fetchMock);
    render(<Chat documents={[doc("doc-a", "lease.pdf", 2)]} onDocumentsChanged={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: /^lease\.pdf/ }));
    const box = screen.getByLabelText("Ask a question about your documents");

    fireEvent.change(box, { target: { value: "asdf" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("Check your question")).toBeTruthy();
    expect(screen.getByText(message)).toBeTruthy();

    fireEvent.change(box, { target: { value: "When did Dana sign?" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("Hidden from the language model: names, email addresses.")).toBeTruthy();

    fireEvent.change(box, { target: { value: "what about it" } });
    fireEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByText("Searched for: What is the lease agreement about?")).toBeTruthy();
    expect(screen.getByText("· AI-written overview")).toBeTruthy();

    // Earlier answered questions go along; the blocked one does not.
    const sent = (fetchMock.mock.calls as unknown as [string, RequestInit][]).map((c) => JSON.parse(c[1].body as string));
    expect(sent[1].history).toBeUndefined();
    expect(sent[2].history).toEqual([{ question: "When did Dana sign?", answer: "In May." }]);
  });

  it("cannot ask before a document is ready", () => {
    render(<Chat documents={[doc("doc-c", "new.pdf", null, "processing")]} onDocumentsChanged={() => {}} />);
    const box = screen.getByLabelText("Ask a question about your documents") as HTMLTextAreaElement;
    expect(box.disabled).toBe(true);
    expect(box.getAttribute("placeholder")).toBe("Upload a document to start asking questions.");
    expect((screen.getByRole("button", { name: "Ask" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("lists every document in the sidebar, picks a ready one and deletes", async () => {
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const deleted = vi.spyOn(api, "deleteDocument").mockResolvedValue(undefined);
    const changed = vi.fn();
    render(
      <Chat
        documents={[
          doc("doc-a", "handbook.pdf", 12),
          doc("doc-b", "notes.md", null),
          doc("doc-c", "new.pdf", null, "processing"),
        ]}
        onDocumentsChanged={changed}
      />,
    );

    expect(screen.getByText("3 files")).toBeTruthy();
    expect(screen.getAllByText("Indexed")).toHaveLength(2);
    expect(screen.getByText("12 pages · 1000 B")).toBeTruthy();
    // Still processing: listed, but it can't be picked yet.
    expect((screen.getByRole("button", { name: /^new\.pdf/ }) as HTMLButtonElement).disabled).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: /^notes\.md/ }));
    expect(screen.getByRole("button", { name: /^notes\.md/ }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: /^handbook\.pdf/ }).getAttribute("aria-pressed")).toBe("false");

    fireEvent.click(screen.getByRole("button", { name: "Delete handbook.pdf" }));
    await vi.waitFor(() => expect(changed).toHaveBeenCalled());
    expect(deleted).toHaveBeenCalledWith("doc-a");
  });
});
