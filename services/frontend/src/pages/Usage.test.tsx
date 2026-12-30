import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { api, Usage } from "../api";
import { UsageCard, UsageNote } from "./Usage";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const usage: Usage = {
  minute_tokens: { used: 1200, limit: 100_000, remaining: 98_800 },
  minute_requests: { used: 2, limit: 7, remaining: 5 },
  hour_requests: { used: 3, limit: 20, remaining: 17 },
  hour_tokens: 2500,
  today_tokens: 34_000,
};

it("shows the credit that is left, and marks it when something has run out", () => {
  const { container, rerender } = render(<UsageNote usage={usage} />);
  const text = "Left: 98,800 tokens and 5 AI requests this minute · 17 AI requests this hour";
  expect(container.textContent).toBe(text);
  expect(container.querySelector(".usage-empty")).toBeNull();
  rerender(<UsageNote usage={{ ...usage, hour_requests: { used: 20, limit: 20, remaining: 0 } }} />);
  expect(container.querySelector(".usage-empty")).toBeTruthy();
});

it("lists the counts on the account card", async () => {
  vi.spyOn(api, "usage").mockResolvedValue(usage);
  render(<UsageCard />);
  expect(await screen.findByText("1,200 of 100,000 used, 98,800 left")).toBeTruthy();
  expect(screen.getByText("3 of 20 used, 17 left")).toBeTruthy();
  expect(screen.getByText("34,000")).toBeTruthy();
});

it("says so when the usage cannot be read", async () => {
  vi.spyOn(api, "usage").mockRejectedValue(new Error("503"));
  render(<UsageCard />);
  expect(await screen.findByText("Usage is not available right now.")).toBeTruthy();
});
