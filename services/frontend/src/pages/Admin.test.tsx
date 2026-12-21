import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, EvalRun, EvaluationsResponse, MetricResult, ModeResult, OfflineControl } from "../api";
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

function control(overrides: Partial<OfflineControl> = {}): OfflineControl {
  return {
    available: true,
    categories: [
      { name: "fact", cases: 10, answerable: 10 },
      { name: "multi_hop", cases: 3, answerable: 3 },
      { name: "unanswerable", cases: 4, answerable: 0 },
    ],
    judge_calls_per_case: 8,
    judge_model: "gemini-test",
    max_calls_per_run: 300,
    daily_call_cap: 350,
    calls_today: 0,
    runs: [],
    ...overrides,
  };
}

function run(overrides: Partial<EvalRun> = {}): EvalRun {
  return {
    id: "run-1",
    status: "succeeded",
    categories: null,
    judge_model: "gemini-test",
    max_calls: 300,
    cases_total: 17,
    cases_done: 17,
    chat_calls: 17,
    judge_calls: 104,
    summary: null,
    error: null,
    imported: false,
    created_at: "2026-12-21T08:00:00Z",
    started_at: "2026-12-21T08:00:00Z",
    finished_at: "2026-12-21T08:30:00Z",
    ...overrides,
  };
}

function respond(offline: OfflineControl = control()): EvaluationsResponse {
  return { library: "DeepEval", modes: [mode("offline"), mode("online")], offline };
}

describe("Admin", () => {
  it("shows one mode at a time, switched by the toggle buttons", async () => {
    const data = respond();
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
    vi.spyOn(api, "evaluations").mockResolvedValue({ ...respond(), modes: [offline, online] });
    render(<Admin />);

    expect(await screen.findByText("0.82")).toBeTruthy();
    // Faithfulness fell: worse. The other offline metrics still have no runs.
    expect(screen.getByText(/0\.08 vs last run · worse/)).toBeTruthy();
    expect(screen.getAllByText("No runs yet")).toHaveLength(4);

    // Keyboard: focusing the chart reads the latest run; Home jumps to the first.
    const chart = screen.getByLabelText(/Faithfulness: 3 runs, latest 0\.82/);
    // The chart's own live readout (the run panel has another status line).
    const readout = () => screen.getAllByRole("status").find((el) => el.closest(".chart"));
    fireEvent.focus(chart);
    expect(readout()?.textContent).toContain("0.82");
    fireEvent.keyDown(chart, { key: "Home" });
    expect(readout()?.textContent).toContain("0.70");

    fireEvent.click(screen.getByRole("button", { name: "Show table" }));
    const rows = screen.getAllByRole("row");
    expect(rows).toHaveLength(4); // header + 3 scores (no runs listed)
    expect(rows[3].textContent).toContain("0.82");

    // The view choice carries over to the other mode.
    fireEvent.click(screen.getByRole("button", { name: "Online" }));
    expect(screen.getByRole("button", { name: "Show charts" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Show charts" }));
    // The no-answer rate going down is better.
    expect(screen.getByText(/0\.10 vs last run · better/)).toBeTruthy();
  });

  it("shows the API error", async () => {
    vi.spyOn(api, "evaluations").mockRejectedValue(new ApiError(403, "Admins only", null));
    render(<Admin />);
    expect(await screen.findByText("Admins only")).toBeTruthy();
  });

  it("starts a run after confirming the Gemini calls it may use", async () => {
    vi.spyOn(api, "evaluations").mockResolvedValue(respond(control({ calls_today: 229 })));
    const start = vi.spyOn(api, "startOfflineRun").mockResolvedValue(run({ status: "queued" }));
    render(<Admin />);

    expect(await screen.findByText("Gemini calls today: 229 of 350")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Run evaluation" }));
    // 17 answers + 13 answerable x 8 judge calls.
    expect(screen.getByText("121 Gemini calls")).toBeTruthy();
    expect(screen.getByText(/121 of 350 left today/)).toBeTruthy();
    expect(start).not.toHaveBeenCalled();

    // Only one category: a smaller estimate, and the run is not charted.
    fireEvent.click(screen.getByLabelText(/fact/));
    fireEvent.click(screen.getByLabelText(/unanswerable/));
    expect(screen.getByText("27 Gemini calls")).toBeTruthy();
    expect(screen.getByText(/only whole-set runs go on the charts/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Start run" }));
    await waitFor(() => expect(start).toHaveBeenCalledWith(["multi_hop"]));
  });

  it("warns when a run would pass the run limit or today's budget", async () => {
    vi.spyOn(api, "evaluations").mockResolvedValue(
      respond(control({ calls_today: 300, max_calls_per_run: 100 })),
    );
    const start = vi.spyOn(api, "startOfflineRun").mockRejectedValue(
      new ApiError(409, "An evaluation run is already in progress", null),
    );
    render(<Admin />);
    fireEvent.click(await screen.findByRole("button", { name: "Run evaluation" }));
    expect(screen.getByText(/A run stops at 100 calls/)).toBeTruthy();
    expect(screen.getByText(/Only 50 calls are left today/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Start run" }));
    expect(await screen.findByText("An evaluation run is already in progress")).toBeTruthy();
    expect(start).toHaveBeenCalledWith(null); // every category: the whole set
  });

  it("blocks runs when the evaluator is down or today's budget is used", async () => {
    const evaluations = vi.spyOn(api, "evaluations").mockResolvedValue(respond(control({ available: false })));
    render(<Admin />);
    expect(await screen.findByText("The evaluator service is not running.")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Run evaluation" }) as HTMLButtonElement).disabled).toBe(true);
    cleanup();

    evaluations.mockResolvedValue(respond(control({ calls_today: 350 })));
    render(<Admin />);
    expect(await screen.findByText("Today's Gemini budget for evaluation is used up.")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Run evaluation" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("shows a running run's progress and resumes a stopped one", async () => {
    const evaluations = vi
      .spyOn(api, "evaluations")
      .mockResolvedValue(respond(control({ runs: [run({ status: "running", cases_done: 5, chat_calls: 5, judge_calls: 32 })] })));
    render(<Admin />);
    expect(await screen.findByText(/Running · 5 of 17 cases · 37 Gemini calls/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Run evaluation" })).toBeNull();
    cleanup();

    const stopped = run({ status: "stopped", cases_done: 9, error: "Daily cap of 350 Gemini calls reached." });
    evaluations.mockResolvedValue(respond(control({ runs: [stopped] })));
    const resume = vi.spyOn(api, "resumeEvalRun").mockResolvedValue({ ...stopped, status: "queued" });
    render(<Admin />);
    expect(await screen.findByText(/Last run stopped at 9 of 17 cases: Daily cap/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Resume" }));
    // 8 cases left, each at most 1 answer + 8 judge calls.
    expect(screen.getByText("72 Gemini calls")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Resume run" }));
    await waitFor(() => expect(resume).toHaveBeenCalledWith("run-1"));
  });

  it("lists runs in the table view", async () => {
    const imported = run({
      imported: true,
      cases_total: 33,
      cases_done: 33,
      chat_calls: 31,
      judge_calls: 188,
      summary: {
        hit_rate: 0.97,
        metrics: { answer_correctness: { mean: 0.71, n: 29 } },
        correct_refusals: { count: 4, total: 4 },
        false_refusals: { count: 6, total: 29 },
        metric_errors: 1,
      },
    });
    vi.spyOn(api, "evaluations").mockResolvedValue(
      respond(control({ runs: [run({ id: "run-2", categories: ["multi_hop"] }), imported] })),
    );
    render(<Admin />);
    fireEvent.click(await screen.findByRole("button", { name: "Show table" }));
    expect(screen.getByText("Runs")).toBeTruthy();
    expect(screen.getByText("multi_hop")).toBeTruthy();
    expect(screen.getByText("· imported")).toBeTruthy();
    expect(screen.getByText("219")).toBeTruthy();
    expect(screen.getByText("0.71")).toBeTruthy();
  });
});
