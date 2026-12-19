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
    score: null,
    measured_at: null,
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
  });

  it("shows the API error", async () => {
    vi.spyOn(api, "evaluations").mockRejectedValue(new ApiError(403, "Admins only", null));
    render(<Admin />);
    expect(await screen.findByText("Admins only")).toBeTruthy();
  });
});
