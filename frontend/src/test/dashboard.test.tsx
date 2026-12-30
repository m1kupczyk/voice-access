import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "@/lib/api";
import { DashboardPage } from "@/pages/user/Dashboard";

vi.mock("@/hooks/useHealth", () => ({ useHealth: () => ({ data: undefined }) }));
vi.mock("@/components/ThemeToggle", () => ({ ThemeToggle: () => null }));

function show(method: "voice" | "pin") {
  vi.spyOn(api, "me").mockResolvedValue({ kind: "user", id: 1, name: "spk01", method, expires_at: 1, failed_since_last_login: 2, previous_login_at: null });
  vi.spyOn(api, "myAttempts").mockResolvedValue({ total: 0, limit: 10, offset: 0, items: [] });
  vi.spyOn(api, "myEnrollRequests").mockResolvedValue({ can_request: method === "voice", expire_hours: 72, max_per_day: 3, pending: null, items: [] });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><MemoryRouter><DashboardPage /></MemoryRouter></QueryClientProvider>);
}

describe("account page by session type", () => {
  beforeEach(() => { vi.restoreAllMocks(); });

  it("explains a PIN session and offers neither a PIN change nor requests", async () => {
    show("pin");
    expect(await screen.findByText(/PIN nie potwierdza, że to Ty/)).toBeInTheDocument();
    expect(await screen.findByText(/Wnioski można składać tylko po zalogowaniu głosem/)).toBeInTheDocument();
    expect(screen.queryByLabelText("Nowy PIN")).toBeNull();
    expect(screen.queryByRole("button", { name: /próbkę|rejestrację/ })).toBeNull();
    expect(screen.queryByText(/zmień PIN i/)).toBeNull();
  });

  it("offers both after a voice login", async () => {
    show("voice");
    expect(await screen.findByLabelText("Nowy PIN")).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: /Dograj próbkę/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Poproś o ponowną rejestrację/ })).toBeInTheDocument();
    expect(screen.queryByText(/PIN nie potwierdza, że to Ty/)).toBeNull();
  });
});
