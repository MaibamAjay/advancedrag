import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, EvaluationsResponse, MetricResult, ModeResult } from "../api";
import Admin from "./Admin";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function metrics(rows: [string, string, MetricResult["stage"], string | null][]): MetricResult[] {
  return rows.map(([key, label, stage, deepeval_metric]) => ({
    key,
    label,
    stage,
    deepeval_metric,
    description: "",
    higher_is_better: key !== "no_answer_rate",
    score: null,
    measured_at: null,
    history: [],
  }));
}

const OFFLINE = metrics([
  ["context_recall", "Context recall", "retriever", "ContextualRecallMetric"],
  ["context_precision", "Context precision", "retriever", "ContextualPrecisionMetric"],
  ["faithfulness", "Faithfulness", "generator", "FaithfulnessMetric"],
  ["answer_relevancy", "Answer relevance", "generator", "AnswerRelevancyMetric"],
  ["answer_correctness", "Answer correctness", "generator", "GEval"],
]);
const ONLINE = metrics([
  ["contextual_relevancy", "Contextual relevancy", "retriever", "ContextualRelevancyMetric"],
  ["no_answer_rate", "No-answer rate", "retriever", null],
  ["faithfulness", "Faithfulness", "generator", "FaithfulnessMetric"],
  ["answer_relevancy", "Answer relevance", "generator", "AnswerRelevancyMetric"],
]);

function mode(name: ModeResult["mode"]): ModeResult {
  const list = name === "offline" ? OFFLINE : ONLINE;
  return { mode: name, description: "", enabled: false, last_run_at: null, sample_count: 0, metrics: list };
}

describe("Admin", () => {
  it("shows one mode at a time, switched by the toggle buttons", async () => {
    const data: EvaluationsResponse = { library: "DeepEval", modes: [mode("offline"), mode("online")] };
    vi.spyOn(api, "evaluations").mockResolvedValue(data);
    render(<Admin />);

    expect(await screen.findByText("Offline evaluation")).toBeTruthy();
    expect(screen.queryByText("Online evaluation")).toBeNull();
    const offline = screen.getByRole("button", { name: "Offline" });
    const online = screen.getByRole("button", { name: "Online" });
    expect(offline.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("Retriever checks")).toBeTruthy();
    expect(screen.getByText("Generator checks")).toBeTruthy();
    for (const label of ["Context recall", "Context precision", "Faithfulness", "Answer relevance", "Answer correctness"]) {
      expect(screen.getByText(label)).toBeTruthy();
    }
    expect(screen.getAllByText("—")).toHaveLength(5);

    fireEvent.click(online);
    expect(screen.getByText("Online evaluation")).toBeTruthy();
    expect(screen.queryByText("Offline evaluation")).toBeNull();
    for (const label of ["Contextual relevancy", "No-answer rate", "Faithfulness", "Answer relevance"]) {
      expect(screen.getByText(label)).toBeTruthy();
    }
    for (const label of ["Context recall", "Context precision", "Answer correctness"]) {
      expect(screen.queryByText(label)).toBeNull();
    }
    expect(screen.getByText("Counted, no LLM judge")).toBeTruthy();
    expect(screen.getAllByText("—")).toHaveLength(4);
    expect(online.getAttribute("aria-pressed")).toBe("true");
    expect(offline.getAttribute("aria-pressed")).toBe("false");
    expect(screen.getAllByText("No runs yet")).toHaveLength(4);
  });

  it("charts each metric's history with the latest score, the change and a table view", async () => {
    const offline = mode("offline");
    offline.metrics = offline.metrics.map((m) =>
      m.key === "faithfulness"
        ? {
            ...m,
            score: 0.82,
            measured_at: "2026-12-20T10:00:00Z",
            history: [
              { at: "2026-12-18T10:00:00Z", score: 0.7 },
              { at: "2026-12-19T10:00:00Z", score: 0.9 },
              { at: "2026-12-20T10:00:00Z", score: 0.82 },
            ],
          }
        : m,
    );
    const online = mode("online");
    online.metrics = online.metrics.map((m) =>
      m.key === "no_answer_rate"
        ? {
            ...m,
            score: 0.1,
            history: [
              { at: "2026-12-19T10:00:00Z", score: 0.2 },
              { at: "2026-12-20T10:00:00Z", score: 0.1 },
            ],
          }
        : m,
    );
    vi.spyOn(api, "evaluations").mockResolvedValue({ library: "DeepEval", modes: [offline, online] });
    render(<Admin />);

    expect(await screen.findByText("0.82")).toBeTruthy();
    // Faithfulness fell: worse. The other offline metrics still have no runs.
    expect(screen.getByText(/0\.08 vs previous run \(worse\)/)).toBeTruthy();
    expect(screen.getAllByText("No runs yet")).toHaveLength(4);

    // Keyboard: focusing the chart reads the latest run; Home jumps to the first.
    const chart = screen.getByLabelText(/Faithfulness: 3 runs, latest 0\.82/);
    fireEvent.focus(chart);
    expect(screen.getByRole("status").textContent).toContain("0.82");
    fireEvent.keyDown(chart, { key: "Home" });
    expect(screen.getByRole("status").textContent).toContain("0.70");

    fireEvent.click(screen.getByRole("button", { name: "Show table" }));
    const rows = screen.getAllByRole("row");
    expect(rows).toHaveLength(4); // header + 3 runs
    expect(rows[3].textContent).toContain("0.82");

    // The view choice carries over to the other mode.
    fireEvent.click(screen.getByRole("button", { name: "Online" }));
    expect(screen.getByRole("button", { name: "Show charts" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Show charts" }));
    // The no-answer rate going down is better.
    expect(screen.getByText(/0\.10 vs previous run \(better\)/)).toBeTruthy();
  });

  it("shows the API error", async () => {
    vi.spyOn(api, "evaluations").mockRejectedValue(new ApiError(403, "Admins only", null));
    render(<Admin />);
    expect(await screen.findByText("Admins only")).toBeTruthy();
  });
});
