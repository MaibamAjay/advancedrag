import { useEffect, useState } from "react";

type Health = { status: string; checks: Record<string, string> };

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/health", { credentials: "include" })
      .then((r) => r.json() as Promise<Health>)
      .then(setHealth)
      .catch(() => setError("API unreachable"));
  }, []);

  return (
    <main>
      <h1>RAG platform</h1>
      <p>Placeholder page. Sign-in, documents and chat arrive in later milestones.</p>
      <h2>API health</h2>
      {error && <p className="error">{error}</p>}
      {!health && !error && <p>Checking…</p>}
      {health && (
        <ul>
          <li>
            status: <strong>{health.status}</strong>
          </li>
          {Object.entries(health.checks).map(([name, value]) => (
            <li key={name}>
              {name}: {value}
            </li>
          ))}
        </ul>
      )}
    </main>
  );
}
