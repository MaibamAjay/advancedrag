import { useState } from "react";
import { api, ApiError, EvalRun, OfflineControl } from "../api";
import { formatScore } from "./ScoreChart";

const ACTIVE: EvalRun["status"][] = ["queued", "running"];

export function activeRun(control: OfflineControl): EvalRun | undefined {
  return control.runs.find((r) => ACTIVE.includes(r.status));
}

function scope(run: EvalRun): string {
  return run.categories === null ? "Whole set" : run.categories.join(", ");
}

function formatTime(value: string | null): string {
  return value === null ? "—" : new Date(value).toLocaleString();
}

type Confirm = { kind: "start" } | { kind: "resume"; run: EvalRun };

interface Props {
  control: OfflineControl;
  onChanged: () => void;
}

/**
 * Start an offline run (with a confirmation that shows the Gemini calls it may use),
 * follow its progress, and resume a run that stopped (budget, daily cap, quota, restart).
 */
export default function EvalRunPanel({ control, onChanged }: Props) {
  const [confirm, setConfirm] = useState<Confirm | null>(null);
  // Unchecked categories (all are checked at first, also when they arrive later).
  const [skipped, setSkipped] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const active = activeRun(control);
  const latest = control.runs[0];
  const left = Math.max(0, control.daily_call_cap - control.calls_today);
  const perCase = control.judge_calls_per_case;

  const chosen = control.categories.filter((c) => !skipped.includes(c.name));
  const estimate =
    confirm?.kind === "resume"
      ? (confirm.run.cases_total - confirm.run.cases_done) * (1 + perCase) // at most
      : chosen.reduce((sum, c) => sum + c.cases + c.answerable * perCase, 0);
  const wholeSet = chosen.length === control.categories.length;

  let blocked: string | null = null;
  if (!control.available) blocked = "The evaluator service is not running.";
  else if (left === 0) blocked = "Today's Gemini budget for evaluation is used up.";

  function toggle(name: string) {
    setSkipped((s) => (s.includes(name) ? s.filter((n) => n !== name) : [...s, name]));
  }

  async function submit() {
    if (!confirm) return;
    setBusy(true);
    setError(null);
    try {
      if (confirm.kind === "resume") await api.resumeEvalRun(confirm.run.id);
      else await api.startOfflineRun(wholeSet ? null : chosen.map((c) => c.name));
      setConfirm(null);
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not start the run");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="eval-run">
      <div className="eval-run-bar">
        <p className="eval-run-status" role="status">
          {active ? (
            <>
              <span className="eval-run-dot" aria-hidden="true" />
              {active.status === "queued"
                ? "Queued, waiting for the evaluator…"
                : `Running · ${active.cases_done} of ${active.cases_total} cases · ${active.chat_calls + active.judge_calls} Gemini calls`}
            </>
          ) : latest?.status === "stopped" ? (
            <>
              Last run stopped at {latest.cases_done} of {latest.cases_total} cases: {latest.error}
            </>
          ) : latest?.status === "failed" ? (
            <>Last run failed: {latest.error}</>
          ) : (
            blocked ?? "Runs the golden set through the app, then DeepEval scores it with Gemini."
          )}
        </p>
        <span className="eval-run-quota">
          Gemini calls today: {control.calls_today} of {control.daily_call_cap}
        </span>
        {!active && latest?.status === "stopped" && (
          <button
            type="button"
            className="app-btn-secondary"
            disabled={!!blocked}
            onClick={() => setConfirm({ kind: "resume", run: latest })}
          >
            Resume
          </button>
        )}
        {!active && (
          <button
            type="button"
            className="app-btn-primary"
            disabled={!!blocked || confirm !== null}
            onClick={() => setConfirm({ kind: "start" })}
          >
            Run evaluation
          </button>
        )}
      </div>

      {confirm && (
        <div className="eval-confirm" role="group" aria-label="Confirm the evaluation run">
          {confirm.kind === "start" && (
            <fieldset className="eval-categories">
              <legend>Categories</legend>
              {control.categories.map((c) => (
                <label key={c.name}>
                  <input type="checkbox" checked={!skipped.includes(c.name)} onChange={() => toggle(c.name)} />
                  {c.name} <span className="app-muted">({c.cases})</span>
                </label>
              ))}
            </fieldset>
          )}
          <p>
            {confirm.kind === "resume" ? "At most " : "About "}
            <strong>{estimate} Gemini calls</strong>
            {confirm.kind === "start" && (
              <span className="app-muted">
                {" "}
                ({chosen.reduce((s, c) => s + c.cases, 0)} answers +{" "}
                {chosen.reduce((s, c) => s + c.answerable, 0)} × {perCase} judge calls)
              </span>
            )}
            . Cached judge calls are free. {left} of {control.daily_call_cap} left today.
          </p>
          {estimate > control.max_calls_per_run && (
            <p className="eval-warn">
              A run stops at {control.max_calls_per_run} calls; resume it to finish.
            </p>
          )}
          {estimate > left && (
            <p className="eval-warn">
              Only {left} calls are left today: the run stops there and can be resumed tomorrow.
            </p>
          )}
          {confirm.kind === "start" && !wholeSet && chosen.length > 0 && (
            <p className="app-muted">Category runs are listed, but only whole-set runs go on the charts.</p>
          )}
          {error && <p className="app-error">{error}</p>}
          <div className="eval-confirm-actions">
            <button
              type="button"
              className="app-btn-primary"
              disabled={busy || (confirm.kind === "start" && chosen.length === 0)}
              onClick={submit}
            >
              {confirm.kind === "resume" ? "Resume run" : "Start run"}
            </button>
            <button
              type="button"
              className="app-btn-secondary"
              disabled={busy}
              onClick={() => {
                setConfirm(null);
                setError(null);
              }}
            >
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

/** Recent runs, newest first (in the table view). */
export function RunsTable({ runs }: { runs: EvalRun[] }) {
  if (runs.length === 0) return null;
  return (
    <table className="eval-table eval-runs-table">
      <caption>Runs</caption>
      <thead>
        <tr>
          <th scope="col">Finished</th>
          <th scope="col">Scope</th>
          <th scope="col">Status</th>
          <th scope="col">Cases</th>
          <th scope="col">Gemini calls</th>
          <th scope="col">Correctness</th>
        </tr>
      </thead>
      <tbody>
        {runs.map((r) => {
          const correctness = r.summary?.metrics.answer_correctness?.mean ?? null;
          return (
            <tr key={r.id}>
              <td>{formatTime(r.finished_at)}</td>
              <td>
                {scope(r)}
                {r.imported && <span className="app-muted"> · imported</span>}
              </td>
              <td>{r.status}</td>
              <td>
                {r.cases_done} / {r.cases_total}
              </td>
              <td>{r.chat_calls + r.judge_calls}</td>
              <td>{correctness === null ? "—" : formatScore(correctness)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
