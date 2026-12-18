import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, citationHref, pagesLabel, streamChat } from "./api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", "X-Request-ID": "rid-1" },
  });
}

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("sends the session cookie on every call, with relative /api URLs", async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ documents: [] }));
    vi.stubGlobal("fetch", fetchMock);

    await api.listDocuments();
    await api.uploadDocument(new File(["hi"], "a.txt"));
    await api.login("a@example.org", "pw");

    const calls = fetchMock.mock.calls as unknown as [string, RequestInit][];
    expect(calls.map(([url]) => url)).toEqual(["/api/documents", "/api/documents", "/api/auth/login"]);
    for (const [, init] of calls) {
      expect(init.credentials).toBe("include");
    }
    // Uploads let the browser set the multipart boundary.
    expect(new Headers(calls[1][1].headers).get("Content-Type")).toBeNull();
    expect(new Headers(calls[2][1].headers).get("Content-Type")).toBe("application/json");
  });

  it("turns error bodies into ApiError with the request id", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResponse({ detail: "Invalid email or password", request_id: "abc" }, 401),
      ),
    );
    const error = await api.login("a@example.org", "bad").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 401, message: "Invalid email or password", requestId: "abc" });
  });

  it("streams chat tokens with credentials and returns the final response", async () => {
    const done = { answer: "Hi [1]", citations: [], reranked: false, no_answer: false };
    const sse =
      'event: token\ndata: {"text": "Hi "}\n\n' +
      'event: token\ndata: {"text": "[1]"}\n\n' +
      `event: done\ndata: ${JSON.stringify(done)}\n\n`;
    const fetchMock = vi.fn(
      async () => new Response(sse, { headers: { "Content-Type": "text/event-stream" } }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const tokens: string[] = [];
    const response = await streamChat("question?", (t) => tokens.push(t));

    const [url, init] = (fetchMock.mock.calls as unknown as [string, RequestInit][])[0];
    expect(url).toBe("/api/chat");
    expect(init.credentials).toBe("include");
    expect(JSON.parse(init.body as string)).toEqual({ question: "question?", stream: true });
    expect(tokens).toEqual(["Hi ", "[1]"]);
    expect(response.answer).toBe("Hi [1]");

    // Scoped to one document: the id goes along with the question.
    await streamChat("question?", () => {}, undefined, "doc-9");
    const [, scoped] = (fetchMock.mock.calls as unknown as [string, RequestInit][])[1];
    expect(JSON.parse(scoped.body as string)).toEqual({ question: "question?", stream: true, document_id: "doc-9" });
  });
});

describe("citation helpers", () => {
  const base = { number: 1, document_id: "doc-1", filename: "a.pdf", snippet: "" };
  it("labels pages and links to the cited page", () => {
    expect(pagesLabel({ page_from: 3, page_to: 3 })).toBe("p. 3");
    expect(pagesLabel({ page_from: 3, page_to: 4 })).toBe("pp. 3–4");
    expect(pagesLabel({ page_from: null, page_to: null })).toBe("");
    expect(citationHref({ ...base, page_from: 3, page_to: 4 })).toBe("/api/documents/doc-1/file#page=3");
    expect(citationHref({ ...base, page_from: null, page_to: null })).toBe("/api/documents/doc-1/file");
  });
});
