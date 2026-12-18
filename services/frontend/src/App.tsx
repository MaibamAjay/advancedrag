import { useCallback, useEffect, useState } from "react";
import { api, ApiError, User } from "./api";
import Home from "./pages/Home";
import Login from "./pages/Login";

type AuthState = { status: "loading" } | { status: "signed-out" } | { status: "signed-in"; user: User };

function go(path: string) {
  if (window.location.pathname !== path) {
    window.history.replaceState(null, "", path + (path === "/login" ? window.location.search : ""));
  }
}

export default function App() {
  const [auth, setAuth] = useState<AuthState>({ status: "loading" });
  const [loadError, setLoadError] = useState<string | null>(null);

  const signedIn = useCallback((user: User) => {
    go("/");
    setAuth({ status: "signed-in", user });
  }, []);

  const signedOut = useCallback(() => {
    go("/login");
    setAuth({ status: "signed-out" });
  }, []);

  useEffect(() => {
    api
      .me()
      .then(signedIn)
      .catch((err: unknown) => {
        if (err instanceof ApiError && err.status === 401) {
          signedOut();
        } else {
          setLoadError("The API is unreachable. Is the backend running?");
        }
      });
  }, [signedIn, signedOut]);

  if (loadError) {
    return (
      <main>
        <p className="error">{loadError}</p>
      </main>
    );
  }
  if (auth.status === "loading") {
    return (
      <main>
        <p>Loading…</p>
      </main>
    );
  }
  if (auth.status === "signed-out") {
    return <Login onSignedIn={signedIn} />;
  }
  return <Home user={auth.user} onSignedOut={signedOut} />;
}
