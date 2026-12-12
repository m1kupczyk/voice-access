import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PinPad } from "@/components/PinPad";

const dots = () => screen.getByTestId("pin-display").querySelectorAll("span.rounded-full").length;

describe("PinPad", () => {
  it("collects digits from buttons and submits the PIN", async () => {
    const onSubmit = vi.fn();
    const user = userEvent.setup();
    render(<PinPad onSubmit={onSubmit} minLength={4} maxLength={6} />);
    const submit = screen.getByRole("button", { name: /zaloguj/i });
    for (const d of ["5", "8", "2"]) await user.click(screen.getByRole("button", { name: `Cyfra ${d}` }));
    expect(dots()).toBe(3);
    expect(submit).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Cyfra 9" }));
    expect(submit).toBeEnabled();
    await user.click(submit);
    expect(onSubmit).toHaveBeenCalledWith("5829");
  });

  it("masks the entry: the digits never appear as text", async () => {
    const user = userEvent.setup();
    render(<PinPad onSubmit={() => {}} minLength={4} maxLength={6} />);
    for (const d of ["7", "3", "0", "4"]) await user.click(screen.getByRole("button", { name: `Cyfra ${d}` }));
    expect(screen.getByTestId("pin-display").textContent).not.toMatch(/\d/);
  });

  it("supports keyboard entry, backspace, escape and enter", async () => {
    const onSubmit = vi.fn();
    const user = userEvent.setup();
    render(<PinPad onSubmit={onSubmit} minLength={4} maxLength={6} />);
    const pad = screen.getByRole("group", { name: "Klawiatura PIN" });
    expect(pad).toHaveFocus();
    await user.keyboard("12a34");
    expect(dots()).toBe(4);
    await user.keyboard("{Backspace}");
    expect(dots()).toBe(3);
    await user.keyboard("{Escape}");
    expect(screen.getByTestId("pin-display")).toHaveTextContent("Wpisz PIN");
    await user.keyboard("9081{Enter}");
    expect(onSubmit).toHaveBeenCalledWith("9081");
  });

  it("stops at maxLength and clears with the button", async () => {
    const user = userEvent.setup();
    render(<PinPad onSubmit={() => {}} minLength={4} maxLength={5} />);
    await user.keyboard("1234567");
    expect(dots()).toBe(5);
    await user.click(screen.getByRole("button", { name: "Wyczyść" }));
    expect(dots()).toBe(0);
  });

  it("does nothing while disabled", async () => {
    const onSubmit = vi.fn();
    const user = userEvent.setup();
    render(<PinPad onSubmit={onSubmit} minLength={1} maxLength={6} disabled />);
    await user.keyboard("1234{Enter}");
    expect(dots()).toBe(0);
    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Cyfra 1" })).toBeDisabled();
  });
});
