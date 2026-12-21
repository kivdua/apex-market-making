import { useState, type FormEvent } from "react";
import { post } from "../api";
import { RiskEvents } from "../components/tables";
import { Button, Card, Empty, Field, Problem, Table } from "../components/ui";
import { METRICS, STRATEGY, clock, number, price, words } from "../format";
import type { Meta, Strategy } from "../types";
import type { Simulation } from "../useSimulation";

const SPEEDS = [1, 5, 20, 100, 1000];

function Setup({ meta, locked, act }: { meta: Meta; locked: boolean; act: (path: string, body?: unknown) => Promise<void> }) {
  const risk = meta.config.risk;
  const [form, setForm] = useState({
    strategy: "rule" as Strategy, scenario: "normal", training_run: "", seed: 4000000, speed: 20, horizon_s: 1800,
    max_inventory: risk.max_inventory, max_order_size: risk.max_order_size,
    max_exposure_usd: risk.max_open_exposure / 100,
    max_drawdown_usd: risk.max_drawdown / 100, max_data_age_s: risk.max_data_age_s,
  });
  const set = (name: keyof typeof form, value: string | number) => setForm((f) => ({ ...f, [name]: value }));
  const numeric = (name: keyof typeof form, label: string, step = 1, hint?: string) => (
    <Field label={label} hint={hint}>
      <input className="field" type="number" required step={step} min={0} value={form[name]}
        onChange={(e) => set(name, e.target.value === "" ? "" : Number(e.target.value))} />
    </Field>
  );
  const learned = form.strategy === "ppo" || form.strategy === "hybrid";
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const { max_inventory, max_order_size, max_exposure_usd, max_drawdown_usd, max_data_age_s, training_run, ...rest } = form;
    void act("/api/simulation/start", {
      ...rest,
      training_run: learned && training_run ? training_run : null,
      risk: { max_inventory, max_order_size, max_exposure_usd, max_drawdown_usd, max_data_age_s },
    });
  };
  return (
    <form onSubmit={submit}>
      <fieldset disabled={locked} className="space-y-4">
        <div className="grid grid-cols-2 gap-3">
          <Field label="Agent">
            <select className="field" value={form.strategy} onChange={(e) => set("strategy", e.target.value)}>
              {meta.strategies.map((s) => (
                <option key={s.id} value={s.id} disabled={!s.available}>
                  {STRATEGY[s.id].label}{s.available ? "" : " (train a policy first)"}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Scenario">
            <select className="field" value={form.scenario} onChange={(e) => set("scenario", e.target.value)}>
              {meta.scenarios.map((s) => <option key={s.name} value={s.name}>{words(s.name)}</option>)}
            </select>
          </Field>
          {learned && (
            <Field label="Trained policy">
              <select className="field" value={form.training_run} onChange={(e) => set("training_run", e.target.value)}>
                {meta.default_checkpoint && <option value="">Published policy</option>}
                {!meta.default_checkpoint && <option value="">Choose a run</option>}
                {meta.trained_runs.map((r) => <option key={r}>{r}</option>)}
              </select>
            </Field>
          )}
          {numeric("seed", "Seed")}
          {numeric("horizon_s", "Session length (s)", 30)}
          <Field label="Replay speed">
            <select className="field" value={form.speed} onChange={(e) => set("speed", Number(e.target.value))}>
              {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
            </select>
          </Field>
        </div>
        <p className="text-xs text-muted">{meta.scenarios.find((s) => s.name === form.scenario)?.description}</p>
        <div>
          <h3 className="mb-2 text-sm font-semibold">Risk limits</h3>
          <div className="grid grid-cols-2 gap-3">
            {numeric("max_inventory", "Maximum inventory (shares)")}
            {numeric("max_order_size", "Maximum order (shares)")}
            {numeric("max_exposure_usd", "Maximum exposure ($)")}
            {numeric("max_drawdown_usd", "Maximum drawdown ($)", 0.01)}
            {numeric("max_data_age_s", "Stale data after (s)", 0.1)}
          </div>
        </div>
        <Button type="submit" primary>Start session</Button>
      </fieldset>
    </form>
  );
}

function Decision({ sim }: { sim: Simulation }) {
  const tick = sim.latest;
  if (!tick) return <Empty>Decisions appear here once a session is running.</Empty>;
  const { label, bid_size, ask_size, reduce, ...diagnostics } = tick.decision;
  const show = (key: string, value: unknown) =>
    typeof value !== "number" ? (value == null ? "None" : String(value))
      : key.startsWith("proposed") ? price(value) : number(value, 2);
  const rows: [string, string][] = [
    ["Decision", words(label).replace("Rl:", "RL: ")],
    ["Bid", tick.quote_bid == null ? "Not quoting" : `${number(bid_size)} at ${price(tick.quote_bid)}`],
    ["Ask", tick.quote_ask == null ? "Not quoting" : `${number(ask_size)} at ${price(tick.quote_ask)}`],
    ["Inventory reduction", reduce ? `${number(reduce)} shares at market` : "None"],
    ...Object.entries(diagnostics).map(([k, v]): [string, string] => [words(k), show(k, v)]),
  ];
  return (
    <dl className="grid grid-cols-2 gap-x-6 gap-y-2 text-sm">
      {rows.map(([k, v]) => (
        <div key={k} className="flex justify-between gap-3 border-b border-line pb-1.5">
          <dt className="text-muted">{k}</dt><dd className="text-right">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export default function ControlCentre({ sim, meta }: { sim: Simulation; meta: Meta }) {
  const [problem, setProblem] = useState<string>();
  const { status, metrics, speed } = sim.state;
  const active = status === "starting" || status === "running" || status === "paused";
  const act = async (path: string, body?: unknown) => {
    setProblem(undefined);
    try {
      await post(path, body);
    } catch (error) {
      setProblem((error as Error).message);
    }
  };
  return (
    <div className="grid items-start gap-4 lg:grid-cols-2">
      <Card title="Session setup" aside="Simulated market and simulated money only">
        <Setup meta={meta} locked={active} act={act} />
      </Card>
      <div className="min-w-0 space-y-4">
        <Card title="Controls" aside={`${words(status)}${sim.latest ? `, ${clock(sim.latest.t)}` : ""}`}>
          <div className="flex flex-wrap items-center gap-2">
            {status === "paused"
              ? <Button onClick={() => act("/api/simulation/resume")}>Resume</Button>
              : <Button disabled={status !== "running"} onClick={() => act("/api/simulation/pause")}>Pause</Button>}
            <Button disabled={!active} onClick={() => act("/api/simulation/stop")} title="End now and save the partial result">Stop and save</Button>
            <Button disabled={status === "idle"} onClick={() => act("/api/simulation/reset")} title="Discard this session">Reset</Button>
            {active && (
              <select aria-label="Change speed" className="field !w-auto" value={speed ?? 20}
                onChange={(e) => act("/api/simulation/speed", { speed: Number(e.target.value) })}>
                {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
              </select>
            )}
          </div>
          {(problem || sim.state.error) && <div className="mt-3"><Problem>{problem ?? sim.state.error}</Problem></div>}
        </Card>
        <Card title="Latest decision"><Decision sim={sim} /></Card>
        <Card title="Agent performance" aside={sim.state.experiment_id && `Saved as ${sim.state.experiment_id}`}>
          {metrics ? (
            <Table>
              <tbody>
                {Object.entries(METRICS).map(([key, m]) => (
                  <tr key={key}><td className="text-muted">{m.label}</td><td className="num">{m.format(Number(metrics[key] ?? NaN))}</td></tr>
                ))}
              </tbody>
            </Table>
          ) : <Empty>Final metrics appear when the session ends.</Empty>}
        </Card>
        <Card title="Risk events"><RiskEvents events={sim.riskEvents.slice(0, 10)} /></Card>
      </div>
    </div>
  );
}
