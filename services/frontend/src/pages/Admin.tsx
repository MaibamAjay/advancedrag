import { CSSProperties, Fragment, useCallback, useEffect, useState } from "react";
import "./Admin.css";
import ScoreChart, { formatScore } from "./ScoreChart";
import EvalRunPanel, { activeRun, RunsTable } from "./EvalRunPanel";
import {
  api,
  ApiError,
  EvalMode,
  EvalStage,
  EvaluationsResponse,
  MetricResult,
  ModeResult,
  OfflineControl,
} from "../api";

const POLL_MS = 5000; // while a run is queued or running

const MODE_TITLES: Record<EvalMode, string> = { offline: "Offline evaluation", online: "Online evaluation" };
const MODE_LABELS: Record<EvalMode, string> = { offline: "Offline", online: "Online" };
const STAGE_TITLES: Record<EvalStage, string> = { retriever: "Retriever checks", generator: "Generator checks" };
const STAGES: EvalStage[] = ["retriever", "generator"];

function formatDate(value: string | null): string {
  return value === null ? "Never" : new Date(value).toLocaleString();
}

/** Change since the previous run, coloured by whether that direction is good for this metric. */
function Delta({ metric }: { metric: MetricResult }) {
  const h = metric.history;
  // Always takes one line, so the charts in a row line up.
  if (h.length === 0) return <span className="metric-delta" />;
  if (h.length === 1) return <span className="metric-delta">First run</span>;
  const change = h[h.length - 1].score - h[h.length - 2].score;
  if (Math.abs(change) < 0.005) {
    return <span className="metric-delta">No change vs last run</span>;
  }
  const good = change > 0 === metric.higher_is_better;
  return (
    <span className={good ? "metric-delta metric-delta-good" : "metric-delta metric-delta-bad"}>
      <span aria-hidden="true">{change > 0 ? "▲" : "▼"}</span> {change > 0 ? "+" : "−"}
      {formatScore(Math.abs(change))} vs last run · {good ? "better" : "worse"}
    </span>
  );
}

/** "ContextualRecallMetric" may wrap only between its words, never mid-word. */
function breakable(name: string) {
  return name.split(/(?=[A-Z][a-z])/).map((part, i) => (
    <Fragment key={i}>
      {i > 0 && <wbr />}
      {part}
    </Fragment>
  ));
}

function MetricTile({ metric }: { metric: MetricResult }) {
  return (
    <li className="metric">
      <div className="metric-top">
        <span className="metric-label">{metric.label}</span>
        <span className={metric.score === null ? "metric-score metric-score-empty" : "metric-score"}>
          {metric.score === null ? "—" : formatScore(metric.score)}
        </span>
      </div>
      <Delta metric={metric} />
      <ScoreChart label={metric.label} points={metric.history} />
      <p className="app-muted metric-description">{metric.description}</p>
      <span className="app-mono">{metric.deepeval_metric ? breakable(metric.deepeval_metric) : "Counted, no LLM judge"}</span>
    </li>
  );
}

/** The accessible twin of the charts: every plotted value, as rows. */
function ScoreTable({ mode }: { mode: ModeResult }) {
  const rows = mode.metrics.flatMap((m) => m.history.map((p) => ({ metric: m.label, ...p })));
  if (rows.length === 0) {
    return <p className="app-muted">No runs yet, so there are no scores to list.</p>;
  }
  return (
    <table className="eval-table">
      <thead>
        <tr>
          <th scope="col">Metric</th>
          <th scope="col">Measured</th>
          <th scope="col">Score</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={`${r.metric}-${r.at}`}>
            <td>{r.metric}</td>
            <td>{formatDate(r.at)}</td>
            <td>{formatScore(r.score)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

interface ModeCardProps {
  mode: ModeResult;
  table: boolean;
  onToggleTable: () => void;
  control?: OfflineControl; // offline only: start runs, follow progress
  onChanged: () => void;
}

function ModeCard({ mode, table, onToggleTable, control, onChanged }: ModeCardProps) {
  return (
    <section className="app-card eval-mode" aria-labelledby={`eval-${mode.mode}`}>
      <div className="eval-mode-head">
        <div>
          <h2 id={`eval-${mode.mode}`} className="eval-mode-title">
            {MODE_TITLES[mode.mode]}
          </h2>
          <p className="app-muted">{mode.description}</p>
        </div>
        <div className="eval-mode-meta">
          <dl className="eval-facts">
            <dt>Last run</dt>
            <dd>{formatDate(mode.last_run_at)}</dd>
            <dt>Samples</dt>
            <dd>{mode.sample_count}</dd>
          </dl>
          {!mode.enabled && <span className="eval-pill">Not set up yet</span>}
          <button type="button" className="app-btn-secondary" aria-pressed={table} onClick={onToggleTable}>
            {table ? "Show charts" : "Show table"}
          </button>
        </div>
      </div>
      {control && <EvalRunPanel control={control} onChanged={onChanged} />}
      {table ? (
        <div className="eval-table-wrap">
          {control && <RunsTable runs={control.runs} />}
          <ScoreTable mode={mode} />
        </div>
      ) : (
        // One grid for both stages: every tile shares its rows (title, change, chart, text),
        // so the charts line up even when a name wraps.
        <div className="eval-stages" style={{ "--total": mode.metrics.length } as CSSProperties}>
          {STAGES.map((stage) => {
            const metrics = mode.metrics.filter((m) => m.stage === stage);
            return (
              <div key={stage} className="eval-stage" style={{ "--cols": metrics.length } as CSSProperties}>
                <h3 className="eval-stage-title">{STAGE_TITLES[stage]}</h3>
                <ul className="metric-grid">
                  {metrics.map((m) => (
                    <MetricTile key={m.key} metric={m} />
                  ))}
                </ul>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}

export default function Admin() {
  const [data, setData] = useState<EvaluationsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<EvalMode>("offline");
  // Chart or table view; the choice carries over when switching mode.
  const [table, setTable] = useState(false);
  const shown = data?.modes.find((m) => m.mode === selected);

  const load = useCallback(() => {
    api
      .evaluations()
      .then((r) => {
        setData(r);
        setError(null);
      })
      .catch((err: unknown) => setError(err instanceof ApiError ? err.message : "Could not load metrics"));
  }, []);

  useEffect(load, [load]);

  // Follow a queued or running run until it finishes.
  const running = data ? activeRun(data.offline) !== undefined : false;
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(load, POLL_MS);
    return () => window.clearInterval(timer);
  }, [running, load]);

  return (
    <section className="app-page eval-page">
      <div className="eval-page-head">
        <div>
          <h1 className="app-page-title">Evaluation</h1>
          <p className="app-muted">
            Retrieval and answer quality, scored with {data?.library ?? "DeepEval"}: each metric's score over time,
            from 0 to 1. Higher is better unless the metric says otherwise.
          </p>
        </div>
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
      </div>
      {error && <p className="app-error">{error}</p>}
      {!data && !error && <p className="app-muted">Loading…</p>}
      {shown && data && (
        <ModeCard
          mode={shown}
          table={table}
          onToggleTable={() => setTable((t) => !t)}
          control={shown.mode === "offline" ? data.offline : undefined}
          onChanged={load}
        />
      )}
    </section>
  );
}
