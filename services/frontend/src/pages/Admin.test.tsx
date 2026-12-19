import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, EvaluationsResponse, MetricResult, ModeResult } from "../api";
import Admin from "./Admin";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const METRICS: MetricResult[] = [
  ["context_recall", "Context recall", "retriever"],
  ["context_precision", "Context precision", "retriever"],
  ["faithfulness", "Faithfulness", "generator"],
  ["answer_relevancy", "Answer relevance", "generator"],
  ["answer_correctness", "Answer correctness", "generator"],
].map(([key, label, stage]) => ({
  key,
  label,
  stage: stage as MetricResult["stage"],
  deepeval_metric: "Metric",
  description: "",
  score: null,
  measured_at: null,
}));

function mode(name: ModeResult["mode"]): ModeResult {
  return { mode: name, description: "", enabled: false, last_run_at: null, sample_count: 0, metrics: METRICS };
}

describe("Admin", () => {
  it("shows both modes with retriever and generator placeholders", async () => {
    const data: EvaluationsResponse = { library: "DeepEval", modes: [mode("offline"), mode("online")] };
    vi.spyOn(api, "evaluations").mockResolvedValue(data);
    render(<Admin />);

    expect(await screen.findByText("Offline evaluation")).toBeTruthy();
    expect(screen.getByText("Online evaluation")).toBeTruthy();
    expect(screen.getAllByText("Retriever checks")).toHaveLength(2);
    expect(screen.getAllByText("Generator checks")).toHaveLength(2);
    for (const label of ["Context recall", "Context precision", "Faithfulness", "Answer relevance", "Answer correctness"]) {
      expect(screen.getAllByText(label)).toHaveLength(2);
    }
    expect(screen.getAllByText("—")).toHaveLength(10);
    expect(screen.getAllByText("Not set up yet")).toHaveLength(2);
  });

  it("shows the API error", async () => {
    vi.spyOn(api, "evaluations").mockRejectedValue(new ApiError(403, "Admins only", null));
    render(<Admin />);
    expect(await screen.findByText("Admins only")).toBeTruthy();
  });
});
