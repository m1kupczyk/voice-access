import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChallengeDigits } from "@/components/ChallengeDigits";
import { secondsLeft, useCountdown } from "@/hooks/useCountdown";
import { fmtClock } from "@/lib/format";

function Probe({ deadline }: { deadline: number | null }) {
  const left = useCountdown(deadline);
  return <span data-testid="left">{left === null ? "none" : Math.ceil(left)}</span>;
}

describe("countdown", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-12T10:00:00Z"));
  });
  afterEach(() => vi.useRealTimers());

  it("secondsLeft never goes below zero", () => {
    expect(secondsLeft(100, 90_000)).toBe(10);
    expect(secondsLeft(100, 200_000)).toBe(0);
  });

  it("counts down to zero and stops", () => {
    const now = Date.now() / 1000;
    render(<Probe deadline={now + 3} />);
    expect(screen.getByTestId("left")).toHaveTextContent("3");
    act(() => vi.advanceTimersByTime(1000));
    expect(screen.getByTestId("left")).toHaveTextContent("2");
    act(() => vi.advanceTimersByTime(5000));
    expect(screen.getByTestId("left")).toHaveTextContent("0");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("null deadline means no countdown", () => {
    render(<Probe deadline={null} />);
    expect(screen.getByTestId("left")).toHaveTextContent("none");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("challenge digits show remaining time, then expiry", () => {
    const now = Date.now() / 1000;
    render(<ChallengeDigits digits="4071" deadline={now + 60} ttl={60} />);
    expect(screen.getByText("4071")).toBeInTheDocument();
    expect(screen.getByRole("timer")).toHaveTextContent("Ważne jeszcze 1:00");
    act(() => vi.advanceTimersByTime(15_000));
    expect(screen.getByRole("timer")).toHaveTextContent("Ważne jeszcze 0:45");
    act(() => vi.advanceTimersByTime(46_000));
    expect(screen.getByRole("timer")).toHaveTextContent("Wyzwanie wygasło");
  });

  it("fmtClock formats minutes and hours", () => {
    expect(fmtClock(0)).toBe("0:00");
    expect(fmtClock(59.2)).toBe("1:00");
    expect(fmtClock(905)).toBe("15:05");
    expect(fmtClock(3600 * 2 + 61)).toBe("2:01:01");
    expect(fmtClock(-5)).toBe("0:00");
  });
});
