import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, DocumentInfo } from "../api";
import Documents from "./Documents";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function doc(overrides: Partial<DocumentInfo>): DocumentInfo {
  return {
    id: overrides.filename ?? "id",
    filename: "file.pdf",
    content_type: "application/pdf",
    size_bytes: 2048,
    status: "ready",
    error: null,
    page_count: null,
    chunk_count: null,
    created_at: "2026-12-18T10:00:00Z",
    updated_at: "2026-12-18T10:00:00Z",
    ...overrides,
  };
}

describe("Documents", () => {
  it("renders every status, the failure reason and ready details", async () => {
    vi.spyOn(api, "listDocuments").mockResolvedValue({
      documents: [
        doc({ filename: "queued.pdf", status: "queued" }),
        doc({ filename: "busy.pdf", status: "processing" }),
        doc({ filename: "done.pdf", status: "ready", page_count: 2, chunk_count: 5 }),
        doc({ filename: "broken.pdf", status: "failed", error: "Could not read the file." }),
      ],
    });
    render(<Documents />);

    expect(await screen.findByText("queued.pdf")).toBeTruthy();
    expect(screen.getByText("Queued")).toBeTruthy();
    expect(screen.getByText("Processing…")).toBeTruthy();
    expect(screen.getByText("Ready")).toBeTruthy();
    expect(screen.getByText("Failed")).toBeTruthy();
    expect(screen.getByText("Could not read the file.")).toBeTruthy();
    expect(screen.getByText("2 pages · 5 chunks")).toBeTruthy();
  });

  it("shows an empty state", async () => {
    vi.spyOn(api, "listDocuments").mockResolvedValue({ documents: [] });
    render(<Documents />);
    expect(await screen.findByText("No documents yet.")).toBeTruthy();
  });
});
