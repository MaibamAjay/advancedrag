import { useEffect, useState } from "react";
import "./Admin.css";
import { api, ApiError, EvalMode, EvalStage, EvaluationsResponse, MetricResult, ModeResult } from "../api";

const MODE_TITLES: Record<EvalMode, string> = { offline: "Offline evaluation", online: "Online evaluation" };
const MODE_LABELS: Record<EvalMode, string> = { offline: "Offline", online: "Online" };
const STAGE_TITLES: Record<EvalStage, string> = { retriever: "Retriever checks", generator: "Generator checks" };
const STAGES: EvalStage[] = ["retriever", "generator"];

function formatScore(score: number | null): string {
  return score === null ? "—" : score.toFixed(2);
}

function formatDate(value: string | null): string {
  return value === null ? "Never" : new Date(value).toLocaleString();
}

function MetricTile({ metric }: { metric: MetricResult }) {
  return (
    <li className="metric">
      <div className="metric-top">
        <span className="metric-label">{metric.label}</span>
        <span className={metric.score === null ? "metric-score metric-score-empty" : "metric-score"}>
          {formatScore(metric.score)}
        </span>
      </div>
      <p className="app-muted metric-description">{metric.description}</p>
      <span className="app-mono">{metric.deepeval_metric ?? "Counted, no LLM judge"}</span>
    </li>
  );
}

function ModeCard({ mode }: { mode: ModeResult }) {
  return (
    <section className="app-card eval-mode" aria-labelledby={`eval-${mode.mode}`}>
      <div className="eval-mode-head">
        <div>
          <h2 id={`eval-${mode.mode}`} className="eval-mode-title">
            {MODE_TITLES[mode.mode]}
          </h2>
          <p className="app-muted">{mode.description}</p>
        </div>
        <span className={mode.enabled ? "eval-pill eval-pill-on" : "eval-pill"}>
          {mode.enabled ? "Active" : "Not set up yet"}
        </span>
      </div>
      <dl className="eval-facts">
        <dt>Last run</dt>
        <dd>{formatDate(mode.last_run_at)}</dd>
        <dt>Samples</dt>
        <dd>{mode.sample_count}</dd>
      </dl>
      {STAGES.map((stage) => (
        <div key={stage} className="eval-stage">
          <h3 className="eval-stage-title">{STAGE_TITLES[stage]}</h3>
          <ul className="metric-grid">
            {mode.metrics
              .filter((m) => m.stage === stage)
              .map((m) => (
                <MetricTile key={m.key} metric={m} />
              ))}
          </ul>
        </div>
      ))}
    </section>
  );
}

export default function Admin() {
  const [data, setData] = useState<EvaluationsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<EvalMode>("offline");
  const shown = data?.modes.find((m) => m.mode === selected);

  useEffect(() => {
    let active = true;
    api
      .evaluations()
      .then((r) => active && setData(r))
      .catch((err: unknown) => active && setError(err instanceof ApiError ? err.message : "Could not load metrics"));
    return () => {
      active = false;
    };
  }, []);

  return (
    <section className="app-page eval-page">
      <div>
        <h1 className="app-page-title">Evaluation</h1>
        <p className="app-muted">
          Retrieval and answer quality, scored with {data?.library ?? "DeepEval"}. Scores run from 0 to 1; higher is
          better unless the metric says otherwise.
        </p>
      </div>
      {error && <p className="app-error">{error}</p>}
      {!data && !error && <p className="app-muted">Loading…</p>}
      {data && (
        <div className="eval-toggle" role="group" aria-label="Evaluation mode">
          {data.modes.map((m) => (
            <button
              key={m.mode}
              type="button"
              className={m.mode === selected ? "eval-toggle-btn active" : "eval-toggle-btn"}
              aria-pressed={m.mode === selected}
              onClick={() => setSelected(m.mode)}
            >
              {MODE_LABELS[m.mode]}
            </button>
          ))}
        </div>
      )}
      {shown && <ModeCard mode={shown} />}
    </section>
  );
}
