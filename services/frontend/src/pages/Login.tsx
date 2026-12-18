import { FormEvent, useEffect, useState } from "react";
import { api, ApiError, PROVIDER_LABELS, Provider, ssoLoginUrl, User } from "../api";

const SSO_ERRORS: Record<string, string> = {
  access_denied: "Sign-in was cancelled.",
  invalid_state: "The sign-in took too long or was started in another tab. Please try again.",
  invalid_token: "The sign-in response could not be verified. Please try again.",
  account_exists:
    "An account with this email already exists. Sign in with your password first, then link the provider from your account page.",
  email_missing: "Your account did not share an email address, so we cannot create an account.",
  sso_unavailable: "The sign-in provider cannot be reached right now. Please try again later.",
  provider_disabled: "That sign-in option is not available.",
  sso_failed: "Sign-in failed. Please try again.",
};

function readSsoError(): string | null {
  const code = new URLSearchParams(window.location.search).get("error");
  if (!code) return null;
  window.history.replaceState(null, "", "/login");
  return SSO_ERRORS[code] ?? SSO_ERRORS.sso_failed;
}

interface Props {
  onSignedIn: (user: User) => void;
}

export default function Login({ onSignedIn }: Props) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [providers, setProviders] = useState<Provider[]>([]);
  const [error, setError] = useState<string | null>(readSsoError);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api
      .providers()
      .then((r) => setProviders(r.providers))
      .catch(() => setProviders([]));
  }, []);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (mode === "register") {
        await api.register(email, password, displayName);
      }
      onSignedIn(await api.login(email, password));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Something went wrong. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="narrow">
      <h1>{mode === "login" ? "Sign in" : "Create account"}</h1>

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      {providers.length > 0 && (
        <div className="sso">
          {providers.map((p) => (
            <a key={p} className="button secondary" href={ssoLoginUrl(p)}>
              Continue with {PROVIDER_LABELS[p]}
            </a>
          ))}
          <p className="divider">or</p>
        </div>
      )}

      <form onSubmit={submit}>
        <label>
          Email
          <input
            type="email"
            autoComplete="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
        </label>
        {mode === "register" && (
          <label>
            Name (optional)
            <input
              autoComplete="name"
              maxLength={200}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
            />
          </label>
        )}
        <label>
          Password
          <input
            type="password"
            autoComplete={mode === "login" ? "current-password" : "new-password"}
            required
            minLength={mode === "register" ? 8 : 1}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        <button type="submit" disabled={busy}>
          {busy ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}
        </button>
      </form>

      <p>
        {mode === "login" ? "No account yet? " : "Already have an account? "}
        <button
          type="button"
          className="link"
          onClick={() => {
            setMode(mode === "login" ? "register" : "login");
            setError(null);
          }}
        >
          {mode === "login" ? "Create one" : "Sign in"}
        </button>
      </p>
    </main>
  );
}
