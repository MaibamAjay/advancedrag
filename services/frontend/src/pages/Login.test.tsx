import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import Login from "./Login";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function stubProviders(providers: string[]) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify({ providers }), { headers: { "Content-Type": "application/json" } })),
  );
}

describe("Login", () => {
  it("shows the enabled SSO providers", async () => {
    stubProviders(["google"]);
    render(<Login onSignedIn={() => {}} />);
    const link = await screen.findByRole("link", { name: /continue with google/i });
    expect(link.getAttribute("href")).toContain("/api/auth/oauth/google");
  });

  it("toggles password visibility", () => {
    stubProviders([]);
    render(<Login onSignedIn={() => {}} />);
    const input = screen.getByLabelText("Password");
    expect(input.getAttribute("type")).toBe("password");
    fireEvent.click(screen.getByRole("button", { name: "Show password" }));
    expect(input.getAttribute("type")).toBe("text");
    expect(screen.getByRole("button", { name: "Hide password" }).getAttribute("aria-pressed")).toBe("true");
  });

  it("links to the privacy page", () => {
    stubProviders([]);
    render(<Login onSignedIn={() => {}} />);
    expect(screen.getByRole("link", { name: "Privacy" }).getAttribute("href")).toBe("/privacy");
  });

  it("switches to account creation", () => {
    stubProviders([]);
    render(<Login onSignedIn={() => {}} />);
    fireEvent.click(screen.getByRole("button", { name: "Create one" }));
    expect(screen.getByRole("heading", { name: "Create account" })).toBeTruthy();
    expect(screen.getByLabelText("Name (optional)")).toBeTruthy();
  });
});
