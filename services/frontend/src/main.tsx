import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource/space-grotesk/600.css";
import "@fontsource/geist/400.css";
import "@fontsource/geist/500.css";
import "@fontsource/geist/600.css";
import "@fontsource/geist-mono/500.css";
import App from "./App";
import Privacy from "./pages/Privacy";
import "./index.css";
import "./theme.css";

// The privacy page is public and needs no sign-in, so it is served outside the app's auth flow.
const page = window.location.pathname === "/privacy" ? <Privacy /> : <App />;

createRoot(document.getElementById("root")!).render(<StrictMode>{page}</StrictMode>);
