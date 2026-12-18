import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { Citation } from "../api";
import { Citations, renderAnswer } from "./Chat";

afterEach(cleanup);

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
