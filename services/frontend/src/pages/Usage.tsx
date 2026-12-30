import { useCallback, useEffect, useState } from "react";
import { api, Credit, Usage } from "../api";

const POLL_MS = 15_000; // used credit comes back as time passes

const count = (n: number) => n.toLocaleString("en-US");

/** The user's usage; null until loaded, or when it cannot be read. */
export function useUsage(): { usage: Usage | null; failed: boolean; refresh: () => void } {
  const [usage, setUsage] = useState<Usage | null>(null);
  const [failed, setFailed] = useState(false);

  const refresh = useCallback(() => {
    api
      .usage()
      .then((u) => {
        setUsage(u);
        setFailed(false);
      })
      .catch(() => {
        setUsage(null); // old numbers would be wrong
        setFailed(true);
      });
  }, []);

  useEffect(refresh, [refresh]);
  const changing = failed || (usage !== null && usage.hour_requests.used > 0);
  useEffect(() => {
    if (!changing) return;
    const timer = window.setInterval(refresh, POLL_MS);
    return () => window.clearInterval(timer);
  }, [changing, refresh]);

  return { usage, failed, refresh };
}

/** One line under the question box. */
export function UsageNote({ usage }: { usage: Usage | null }) {
  if (!usage) return null;
  const { minute_tokens, minute_requests, hour_requests } = usage;
  const empty = [minute_tokens, minute_requests, hour_requests].some((c) => c.remaining === 0);
  return (
    <p className={`app-mono usage-note${empty ? " usage-empty" : ""}`}>
      Left: {count(minute_tokens.remaining)} tokens and {minute_requests.remaining} AI requests this minute ·{" "}
      {hour_requests.remaining} AI requests this hour
    </p>
  );
}

function Row({ label, credit }: { label: string; credit: Credit }) {
  return (
    <>
      <dt>{label}</dt>
      <dd>
        {count(credit.used)} of {count(credit.limit)} used, {count(credit.remaining)} left
      </dd>
    </>
  );
}

/** The Account tab's card. */
export function UsageCard() {
  const { usage, failed } = useUsage();
  return (
    <div className="app-card">
      <h2 className="panel-title">AI usage</h2>
      {failed && <p className="app-muted">Usage is not available right now.</p>}
      {usage && (
        <dl className="app-facts">
          <Row label="Tokens, last minute" credit={usage.minute_tokens} />
          <Row label="AI requests, last minute" credit={usage.minute_requests} />
          <Row label="AI requests, last hour" credit={usage.hour_requests} />
          <dt>Tokens, last hour</dt>
          <dd>{count(usage.hour_tokens)}</dd>
          <dt>Tokens today</dt>
          <dd>{count(usage.today_tokens)}</dd>
        </dl>
      )}
      <p className="app-muted">
        Tokens are the pieces of text the AI reads and writes. One question uses up to 4 AI requests. The day starts at
        midnight Pacific time.
      </p>
    </div>
  );
}
