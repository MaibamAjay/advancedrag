import { useEffect, useState } from "react";
import { api, PROVIDER_LABELS, Provider, ssoLoginUrl, User } from "../api";
import Chat from "./Chat";
import Documents from "./Documents";

interface Props {
  user: User;
  onSignedOut: () => void;
}

export default function Home({ user, onSignedOut }: Props) {
  const [enabled, setEnabled] = useState<Provider[]>([]);
  const [tab, setTab] = useState<"chat" | "documents" | "account">("chat");

  useEffect(() => {
    api
      .providers()
      .then((r) => setEnabled(r.providers))
      .catch(() => setEnabled([]));
  }, []);

  async function signOut() {
    try {
      await api.logout();
    } finally {
      onSignedOut();
    }
  }

  const linkable = enabled.filter((p) => !user.providers.includes(p));

  return (
    <main>
      <header className="bar">
        <strong>RAG platform</strong>
        <span>
          {user.display_name ?? user.email}{" "}
          <button type="button" className="secondary" onClick={signOut}>
            Sign out
          </button>
        </span>
      </header>

      <nav className="tabs">
        {(["chat", "documents", "account"] as const).map((name) => (
          <button
            key={name}
            type="button"
            className={tab === name ? "tab active" : "tab"}
            onClick={() => setTab(name)}
          >
            {name[0].toUpperCase() + name.slice(1)}
          </button>
        ))}
      </nav>

      {tab === "chat" && <Chat />}
      {tab === "documents" && <Documents />}
      {tab === "account" && (
        <section>
          <h2>Account</h2>
          <ul>
            <li>Email: {user.email}</li>
            <li>Password sign-in: {user.has_password ? "yes" : "no"}</li>
            <li>
              Linked sign-in providers:{" "}
              {user.providers.length
                ? user.providers.map((p) => PROVIDER_LABELS[p]).join(", ")
                : "none"}
            </li>
          </ul>
          {linkable.length > 0 && (
            <div className="sso">
              {linkable.map((p) => (
                <a key={p} className="button secondary" href={ssoLoginUrl(p)}>
                  Link {PROVIDER_LABELS[p]} account
                </a>
              ))}
            </div>
          )}
        </section>
      )}
    </main>
  );
}
