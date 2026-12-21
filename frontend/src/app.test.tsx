import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { thin } from "./components/charts";
import { clock, price, usd } from "./format";
import { mergeCurves, niceDomain } from "./pages/Compare";
import type { Curve, Tick } from "./types";
import { applyMessages, emptyFeed } from "./useSimulation";

const tick = (step: number, extra: Partial<Tick> = {}) =>
  ({
    type: "tick", step, t: step, bid: 99990, ask: 100010, mid: 100000, spread: 20, microprice: 100001,
    imbalance: 0.1, volatility: 1, flow_imbalance: 0, trade_intensity: 1, bids: [[99990, 50]], asks: [[100010, 70]],
    quote_bid: 99990, quote_ask: null, decision: { label: "mpc", bid_size: 50, ask_size: 0, reduce: 0, solve_ms: 2.5 },
    inventory: 40, cash: 960000, equity: 1000012.5, pnl: 12.5, unrealised: 3, drawdown: 1, max_drawdown: 4,
    risk_state: "normal", data_age_s: 1, cancels: 0, orders_sent: 5, fills: 2, violations: 0, trades: [], risk_events: [],
    ...extra,
  }) as Tick & { type: "tick" };

const meta = {
  strategies: ["rule", "ppo", "mpc", "hybrid"].map((id) => ({ id, available: id !== "ppo" })),
  scenarios: [{ name: "normal", description: "Base market" }, { name: "price_crash", description: "Crash" }],
  actions: [], trained_runs: [], default_checkpoint: false,
  config: { session: { horizon_s: 1800, initial_cash: 1e8 }, risk: { max_inventory: 300, max_order_size: 100, max_open_exposure: 5e7, max_drawdown: 40000, max_data_age_s: 2.5 } },
  training_defaults: { total_timesteps: 1e6, n_envs: 3, seed: 11, learning_rate: 3e-4, ent_coef: 0.01, eval_every: 5e4 },
};
const state = (status: string) => ({
  type: "state", status, strategy: "mpc", scenario: meta.scenarios[0], seed: 1, config: meta.config,
  config_digest: "abc", speed: 20, agent_version: "mpc-1", error: null, metrics: null, experiment_id: null,
});

class FakeSocket {
  static last: FakeSocket;
  onopen?: () => void; onmessage?: (e: { data: string }) => void; onclose?: () => void;
  constructor(public url: string) { FakeSocket.last = this; setTimeout(() => this.onopen?.()); }
  close() { this.onclose?.(); }
  push(message: unknown) { this.onmessage?.({ data: JSON.stringify(message) }); }
}
const calls: { path: string; body: any }[] = [];
let responses: Record<string, { status?: number; body: unknown }>;

beforeEach(() => {
  calls.length = 0;
  location.hash = "";
  responses = { "/api/meta": { body: meta }, "/api/training/runs": { body: [] }, "/api/experiments": { body: [] } };
  vi.stubGlobal("WebSocket", FakeSocket);
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    if (init?.method === "POST") calls.push({ path, body: init.body && JSON.parse(String(init.body)) });
    const { status = 200, body } = responses[path] ?? { body: {} };
    return new Response(JSON.stringify(body), { status });
  });
});
afterEach(() => vi.unstubAllGlobals());

describe("live feed", () => {
  it("appends ticks, collects events and clears on reset", () => {
    const event = { t: 2, rule: "max_inventory", action: "clip", detail: "", violation: true };
    let feed = applyMessages(emptyFeed, [state("running") as never, tick(1), tick(2, { risk_events: [event] })]);
    expect(feed.state.status).toBe("running");
    expect(feed.ticks.map((t) => t.step)).toEqual([1, 2]);
    expect(feed.riskEvents).toEqual([event]);
    feed = applyMessages(feed, [{ type: "reset" }]);
    expect(feed.ticks).toEqual([]);
  });
  it("replaces rather than duplicates history after a reconnect", () => {
    const feed = applyMessages(emptyFeed, [tick(1), tick(2)]);
    expect(applyMessages(feed, [{ type: "history", ticks: [tick(1), tick(2), tick(3)] }]).ticks).toHaveLength(3);
  });
});

describe("helpers", () => {
  it("formats money, prices, times and missing values", () => {
    expect([usd(-12.5), price(100010), clock(125), usd(null)]).toEqual(["−$12.50", "$1,000.10", "2:05", "–"]);
  });
  it("thins long series but keeps the last point", () => {
    const out = thin(Array.from({ length: 1801 }, (_, i) => i), 500);
    expect(out.length).toBeLessThanOrEqual(500);
    expect(out.at(-1)).toBe(1800);
  });
  it("rounds a shared axis outwards", () => {
    expect(niceDomain(-430, 1830)).toEqual([-1000, 2000]);
    expect(niceDomain(0, 0)).toEqual([0, 0]);
  });
  it("computes drawdown from the running peak", () => {
    const curve: Curve = { strategy: "mpc", scenario: "normal", seed: 1, t: [1, 2, 3], pnl: [5, 2, 8], inventory: [], mid: [] };
    expect(mergeCurves([curve]).drawdown.map((r) => r.mpc)).toEqual([0, -3, 0]);
  });
});

describe("application", () => {
  it("shows live values pushed over the WebSocket", async () => {
    render(<App />);
    await screen.findByText("Connected to simulator");
    FakeSocket.last.push(state("running"));
    FakeSocket.last.push(tick(65));
    expect(await screen.findByText("$1,000,012.50")).toBeTruthy();
    expect(screen.getByText("40 shares")).toBeTruthy();
    expect(screen.getByText("$999.90 / $1,000.10")).toBeTruthy();
  });

  it("starts a session with the chosen agent, scenario and risk limits", async () => {
    location.hash = "#control";
    const user = userEvent.setup();
    render(<App />);
    await user.selectOptions(await screen.findByLabelText("Agent"), "mpc");
    await user.selectOptions(screen.getByLabelText("Scenario"), "price_crash");
    const limit = screen.getByLabelText("Maximum inventory (shares)");
    await user.clear(limit);
    await user.type(limit, "150");
    await user.click(screen.getByRole("button", { name: "Start session" }));
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]!.path).toBe("/api/simulation/start");
    expect(calls[0]!.body).toMatchObject({
      strategy: "mpc", scenario: "price_crash", training_run: null,
      risk: { max_inventory: 150, max_order_size: 100, max_exposure_usd: 500000, max_drawdown_usd: 400, max_data_age_s: 2.5 },
    });
  });

  it("disables untrained agents and shows the server's refusal", async () => {
    location.hash = "#control";
    responses["/api/simulation/start"] = { status: 422, body: { detail: "seed is reserved" } };
    render(<App />);
    const ppo = await screen.findByRole<HTMLOptionElement>("option", { name: /PPO/ });
    expect(ppo.disabled).toBe(true);
    await userEvent.click(screen.getByRole("button", { name: "Start session" }));
    expect((await screen.findByRole("alert")).textContent).toBe("seed is reserved");
  });

  it("pauses a running session and shows its latest decision", async () => {
    location.hash = "#control";
    render(<App />);
    await screen.findByText("Connected to simulator");
    FakeSocket.last.push(state("running"));
    FakeSocket.last.push(tick(3));
    const decision = await screen.findByRole("region", { name: "Latest decision" });
    await waitFor(() => expect(within(decision).getByText("50 at $999.90")).toBeTruthy());
    await userEvent.click(screen.getByRole("button", { name: "Pause" }));
    expect(calls[0]!.path).toBe("/api/simulation/pause");
  });

  it("launches a training run", async () => {
    location.hash = "#training";
    responses["/api/training/runs/demo"] = {
      body: { run_id: "demo", status: "running", total_timesteps: 200000, config: null, rollouts: [], evaluations: [], checkpoints: [] },
    };
    render(<App />);
    await userEvent.type(await screen.findByLabelText(/Run name/), "demo");
    await userEvent.click(screen.getByRole("button", { name: "Start training" }));
    await waitFor(() => expect(calls[0]?.path).toBe("/api/training/runs"));
    expect(calls[0]!.body).toMatchObject({ run_id: "demo", total_timesteps: 200000, learning_rate: 0.0003 });
    expect(await screen.findByText("Waiting for the first rollout.")).toBeTruthy();
  });

  it("explains how to produce results when there are none", async () => {
    location.hash = "#compare";
    responses["/api/comparison"] = { status: 404, body: { detail: "no evaluation yet" } };
    render(<App />);
    expect(await screen.findByText("no evaluation yet")).toBeTruthy();
  });
});
