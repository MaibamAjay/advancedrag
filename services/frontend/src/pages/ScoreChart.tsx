import { KeyboardEvent, PointerEvent, useLayoutEffect, useRef, useState } from "react";
import { ScorePoint } from "../api";

// One metric's score over time, on a fixed 0-1 axis so every chart on the page compares.
// Drawn at the tile's real width and a fixed height, so text never scales with the tile.
const DEFAULT_W = 240; // until measured (and in tests, which have no layout)
const MIN_W = 120;
const H = 104;
const LEFT = 26;
const RIGHT = 10;
const TOP = 8;
const BOTTOM = 20;
const PLOT_H = H - TOP - BOTTOM;
const Y_TICKS = [0, 0.5, 1];

export function formatScore(score: number): string {
  return score.toFixed(2);
}

export function formatDay(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function formatMoment(iso: string): string {
  return new Date(iso).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

const clamp = (v: number) => Math.min(1, Math.max(0, v));
const yOf = (score: number) => TOP + (1 - clamp(score)) * PLOT_H;

interface Props {
  label: string;
  points: ScorePoint[];
}

export default function ScoreChart({ label, points }: Props) {
  const [active, setActive] = useState<number | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(DEFAULT_W);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => setW(Math.max(MIN_W, Math.round(entry.contentRect.width))));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  const PLOT_W = W - LEFT - RIGHT;

  const times = points.map((p) => Date.parse(p.at));
  const t0 = Math.min(...times);
  const t1 = Math.max(...times);
  const xOf = (t: number) => (t1 === t0 ? LEFT + PLOT_W / 2 : LEFT + ((t - t0) / (t1 - t0)) * PLOT_W);
  const xs = times.map(xOf);
  const ys = points.map((p) => yOf(p.score));
  const last = points.length - 1;

  const grid = (
    <g className="chart-grid">
      {Y_TICKS.map((v) => (
        <g key={v}>
          <line x1={LEFT} x2={W - RIGHT} y1={yOf(v)} y2={yOf(v)} />
          <text x={LEFT - 6} y={yOf(v)} dy="0.32em" textAnchor="end">
            {v === 0.5 ? "0.5" : String(v)}
          </text>
        </g>
      ))}
    </g>
  );

  if (points.length === 0) {
    return (
      <div className="chart" ref={ref}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${label}: no runs yet`}>
          {grid}
          <text className="chart-empty" x={LEFT + PLOT_W / 2} y={yOf(0.75)} dy="0.32em" textAnchor="middle">
            No runs yet
          </text>
        </svg>
      </div>
    );
  }

  const line = xs.map((x, i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${ys[i].toFixed(1)}`).join(" ");
  const area = `${line} L${xs[last].toFixed(1)},${TOP + PLOT_H} L${xs[0].toFixed(1)},${TOP + PLOT_H} Z`;

  function nearest(event: PointerEvent<SVGSVGElement>): number {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = rect.width ? ((event.clientX - rect.left) / rect.width) * W : 0;
    let best = 0;
    xs.forEach((px, i) => {
      if (Math.abs(px - x) < Math.abs(xs[best] - x)) best = i;
    });
    return best;
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const current = active ?? last;
    const next =
      event.key === "ArrowLeft"
        ? Math.max(0, current - 1)
        : event.key === "ArrowRight"
          ? Math.min(last, current + 1)
          : event.key === "Home"
            ? 0
            : event.key === "End"
              ? last
              : null;
    if (next === null) return;
    event.preventDefault();
    setActive(next);
  }

  const shown = active === null ? null : points[active];
  const summary = `${label}: ${points.length} ${points.length === 1 ? "run" : "runs"}, latest ${formatScore(points[last].score)}. Use the arrow keys to read each run.`;

  return (
    <div
      className="chart"
      ref={ref}
      tabIndex={0}
      aria-label={summary}
      onKeyDown={onKeyDown}
      onFocus={() => setActive((a) => a ?? last)}
      onBlur={() => setActive(null)}
    >
      <svg
        width={W} height={H} viewBox={`0 0 ${W} ${H}`}
        aria-hidden="true"
        onPointerMove={(e) => setActive(nearest(e))}
        onPointerLeave={() => setActive(null)}
      >
        {grid}
        <g className="chart-x">
          <text x={xs[0]} y={H - 6} textAnchor={points.length === 1 ? "middle" : "start"}>
            {formatDay(points[0].at)}
          </text>
          {points.length > 1 && (
            <text x={xs[last]} y={H - 6} textAnchor="end">
              {formatDay(points[last].at)}
            </text>
          )}
        </g>
        <path className="chart-area" d={area} />
        <path className="chart-line" d={line} />
        {active !== null && <line className="chart-crosshair" x1={xs[active]} x2={xs[active]} y1={TOP} y2={TOP + PLOT_H} />}
        <circle className="chart-dot" cx={xs[active ?? last]} cy={ys[active ?? last]} r={4} />
        {/* the whole plot is the hit area: the pointer only has to be nearest in x */}
        <rect className="chart-hit" x={0} y={0} width={W} height={H} />
      </svg>
      {shown && active !== null && (
        <div
          className={xs[active] > W / 2 ? "chart-tip chart-tip-left" : "chart-tip"}
          style={{ left: `${(xs[active] / W) * 100}%`, top: `${(ys[active] / H) * 100}%` }}
          role="status"
        >
          <strong>{formatScore(shown.score)}</strong>
          <span>{formatMoment(shown.at)}</span>
        </div>
      )}
    </div>
  );
}
