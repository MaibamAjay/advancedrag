import { useCallback, useEffect, useState } from "react";
import "./Home.css";
import { api, DocumentInfo, PROVIDER_LABELS, Provider, ssoLoginUrl, User } from "../api";
import { BRAND, BrandMark } from "../brand";
import Admin from "./Admin";
import Chat from "./Chat";
import Documents from "./Documents";
import { UsageCard } from "./Usage";

type Tab = "chat" | "documents" | "account" | "admin";
const POLL_MS = 3000;
const TABS: Tab[] = ["chat", "documents", "account"];
const ADMIN_TABS: Tab[] = [...TABS, "admin"];

function initials(user: User): string {
  const source = user.display_name?.trim() || user.email.split("@")[0];
  const words = source.split(/[\s._-]+/).filter(Boolean);
  const letters = words.length > 1 ? words[0][0] + words[words.length - 1][0] : source.slice(0, 2);
  return letters.toUpperCase();
}

interface Props {
  user: User;
  onSignedOut: () => void;
}

export default function Home({ user, onSignedOut }: Props) {
  const [enabled, setEnabled] = useState<Provider[]>([]);
  const [tab, setTab] = useState<Tab>("chat");
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);

  useEffect(() => {
    api
      .providers()
      .then((r) => setEnabled(r.providers))
      .catch(() => setEnabled([]));
  }, []);

  const refreshDocuments = useCallback(() => {
    api
      .listDocuments()
      .then((r) => setDocuments(r.documents))
      .catch(() => {
        // keep the last list; the next refresh retries
      });
  }, []);

  // Reload the list whenever the user comes back to the chat (new uploads may be ready),
  // and poll while anything there is still being processed.
  useEffect(() => {
    if (tab === "chat") refreshDocuments();
  }, [tab, refreshDocuments]);
  const processing = documents.some((d) => d.status === "queued" || d.status === "processing");
  useEffect(() => {
    if (tab !== "chat" || !processing) return;
    const timer = window.setInterval(refreshDocuments, POLL_MS);
    return () => window.clearInterval(timer);
  }, [tab, processing, refreshDocuments]);

  async function signOut() {
    try {
      await api.logout();
    } finally {
      onSignedOut();
    }
  }

  const linkable = enabled.filter((p) => !user.providers.includes(p));
  const ready = documents.filter((d) => d.status === "ready");
  const name = user.display_name?.trim() || user.email;

  return (
    <div className="app">
      <header className="app-header">
        <div className="app-header-inner">
          <div className="app-brand">
            <BrandMark size={20} />
            <span className="app-title">{BRAND}</span>
            <span className="app-chip">
              {ready.length} {ready.length === 1 ? "doc" : "docs"}
            </span>
          </div>

          <nav className="app-tabs" aria-label="Workspace sections">
            {(user.is_admin ? ADMIN_TABS : TABS).map((t) => (
              <button
                key={t}
                type="button"
                className={tab === t ? "app-tab active" : "app-tab"}
                aria-current={tab === t ? "page" : undefined}
                onClick={() => setTab(t)}
              >
                {t[0].toUpperCase() + t.slice(1)}
              </button>
            ))}
          </nav>

          <div className="app-user">
            <span className="app-avatar" aria-hidden="true">
              {initials(user)}
            </span>
            <span className="app-user-name">{name}</span>
            <button type="button" className="app-btn-secondary" onClick={signOut}>
              Sign out
            </button>
          </div>
        </div>
      </header>

      <main className={`app-main app-main-${tab}`}>
        {tab === "chat" && <Chat documents={documents} onDocumentsChanged={refreshDocuments} />}
        {tab === "documents" && <Documents />}
        {tab === "admin" && user.is_admin && <Admin />}
        {tab === "account" && (
          <section className="app-page">
            <h1 className="app-page-title">Account</h1>
            <div className="app-card">
              <dl className="app-facts">
                <dt>Email</dt>
                <dd>{user.email}</dd>
                <dt>Name</dt>
                <dd>{user.display_name ?? "Not set"}</dd>
                <dt>Password sign-in</dt>
                <dd>{user.has_password ? "Yes" : "No"}</dd>
                <dt>Linked sign-in providers</dt>
                <dd>{user.providers.length ? user.providers.map((p) => PROVIDER_LABELS[p]).join(", ") : "None"}</dd>
              </dl>
              {linkable.length > 0 && (
                <div className="app-card-actions">
                  {linkable.map((p) => (
                    <a key={p} className="app-btn-secondary" href={ssoLoginUrl(p)}>
                      Link {PROVIDER_LABELS[p]} account
                    </a>
                  ))}
                </div>
              )}
            </div>
            <UsageCard />
          </section>
        )}
      </main>

    </div>
  );
}
