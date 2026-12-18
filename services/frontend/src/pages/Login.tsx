import { FormEvent, useEffect, useState } from "react";
import "./Login.css";
import { api, ApiError, PROVIDER_LABELS, Provider, ssoLoginUrl, User } from "../api";
import { BRAND, BrandMark } from "../brand";
import { Icon } from "../icons";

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

function ProviderLogo({ provider }: { provider: Provider }) {
  if (provider === "google") {
    return (
      <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
        <path fill="#4285F4" d="M23.745 12.27c0-.7-.06-1.4-.19-2.07H12v4.51h6.6c-.29 1.52-1.14 2.82-2.4 3.68v3.05h3.88c2.27-2.09 3.665-5.17 3.665-9.17Z" />
        <path fill="#34A853" d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.88-3.05c-1.08.72-2.45 1.16-4.05 1.16-3.12 0-5.77-2.11-6.72-4.96H1.29v3.14C3.26 21.3 7.31 24 12 24Z" />
        <path fill="#FBBC05" d="M5.28 14.24c-.24-.72-.38-1.49-.38-2.24s.14-1.52.38-2.24V6.62H1.29C.47 8.24 0 10.06 0 12s.47 3.76 1.29 5.38l3.99-3.14Z" />
        <path fill="#EA4335" d="M12 4.75c1.77 0 3.35.61 4.6 1.8l3.42-3.42C17.95 1.19 15.24 0 12 0 7.31 0 3.26 2.7 1.29 6.62l3.99 3.14c.95-2.85 3.6-4.96 6.72-4.96Z" />
      </svg>
    );
  }
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
      <path fill="#F25022" d="M1 1h10.5v10.5H1z" />
      <path fill="#7FBA00" d="M12.5 1H23v10.5H12.5z" />
      <path fill="#00A4EF" d="M1 12.5h10.5V23H1z" />
      <path fill="#FFB900" d="M12.5 12.5H23V23H12.5z" />
    </svg>
  );
}

interface Props {
  onSignedIn: (user: User) => void;
}

export default function Login({ onSignedIn }: Props) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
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

  const signingIn = mode === "login";

  return (
    <div className="auth">
      <aside className="auth-panel">
        <header className="auth-brand">
          <BrandMark size={20} />
          <span className="auth-title">{BRAND}</span>
        </header>

        <div className="auth-pitch">
          <div className="auth-pitch-text">
            <h1 className="auth-display">Every answer traced to its source.</h1>
            <p className="auth-muted">
              Upload PDFs, Word, PowerPoint, HTML and text files, then ask questions. Each answer cites the document
              and page it came from.
            </p>
          </div>

          <article className="auth-card" aria-label="Example answer">
            <header className="auth-row">
              <h3 className="auth-title">Refund policy</h3>
              <span className="auth-mono auth-accent">Example answer</span>
            </header>
            <p className="auth-muted auth-card-body">
              Hardware can be returned within 30 days of delivery <span className="auth-cite">[1]</span>, and refunds
              are paid to the original payment method <span className="auth-cite">[2]</span>.
            </p>
            <footer className="auth-row auth-card-foot">
              <span className="auth-mono">handbook.pdf · p. 2</span>
              <span className="auth-mono auth-accent">2 sources</span>
            </footer>
          </article>
        </div>
      </aside>

      <main className="auth-main">
        <div className="auth-brand auth-mobile-brand">
          <BrandMark size={18} />
          <span className="auth-title">{BRAND}</span>
        </div>

        <section className="auth-form-wrap">
          <div className="auth-heading">
            <h2 className="auth-headline">{signingIn ? "Sign in" : "Create account"}</h2>
            <p className="auth-muted">
              {signingIn ? "Sign in to search and chat with your documents." : "Create an account to start uploading documents."}
            </p>
          </div>

          {error && (
            <p className="auth-error" role="alert">
              {error}
            </p>
          )}

          {providers.length > 0 && (
            <>
              <div className="auth-sso">
                {providers.map((p) => (
                  <a key={p} className="auth-btn auth-btn-secondary" href={ssoLoginUrl(p)}>
                    <ProviderLogo provider={p} />
                    <span>Continue with {PROVIDER_LABELS[p]}</span>
                  </a>
                ))}
              </div>
              <div className="auth-divider">
                <span>or</span>
              </div>
            </>
          )}

          <form className="auth-form" onSubmit={submit}>
            <label className="auth-field">
              <span className="auth-label">Email</span>
              <span className="auth-input-wrap">
                <Icon name="mail" />
                <input
                  type="email"
                  autoComplete="email"
                  inputMode="email"
                  required
                  placeholder="you@example.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </span>
            </label>

            {!signingIn && (
              <label className="auth-field">
                <span className="auth-label">Name (optional)</span>
                <span className="auth-input-wrap">
                  <Icon name="person" />
                  <input
                    autoComplete="name"
                    maxLength={200}
                    placeholder="Your name"
                    value={displayName}
                    onChange={(e) => setDisplayName(e.target.value)}
                  />
                </span>
              </label>
            )}

            <div className="auth-field">
              <label htmlFor="auth-password" className="auth-label">
                Password
              </label>
              <span className="auth-input-wrap">
                <Icon name="lock" />
                <input
                  id="auth-password"
                  className="auth-has-toggle"
                  type={showPassword ? "text" : "password"}
                  autoComplete={signingIn ? "current-password" : "new-password"}
                  required
                  minLength={signingIn ? 1 : 8}
                  placeholder={signingIn ? "Enter your password" : "At least 8 characters"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
                <button
                  type="button"
                  className="auth-toggle"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  aria-pressed={showPassword}
                  onClick={() => setShowPassword(!showPassword)}
                >
                  <Icon name={showPassword ? "hide" : "show"} />
                </button>
              </span>
            </div>

            <button type="submit" className="auth-btn auth-btn-primary" disabled={busy}>
              {busy ? "Please wait…" : signingIn ? "Sign in" : "Create account"}
            </button>
          </form>

          <p className="auth-switch">
            {signingIn ? "No account yet?" : "Already have an account?"}
            <button
              type="button"
              className="auth-link"
              onClick={() => {
                setMode(signingIn ? "register" : "login");
                setError(null);
              }}
            >
              {signingIn ? "Create one" : "Sign in"}
            </button>
          </p>
        </section>

        <footer className="auth-row auth-form-wrap auth-main-foot">
          <span className="auth-mono">Your documents are visible only to you</span>
          <a className="auth-foot-link" href="/privacy">
            Privacy
          </a>
        </footer>
      </main>
    </div>
  );
}
