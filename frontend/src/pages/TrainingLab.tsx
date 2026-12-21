import { useState, type FormEvent } from "react";
import { post, useFetch } from "../api";
import { LinePlot } from "../components/charts";
import { Button, Card, Empty, Field, Problem, Status, Table } from "../components/ui";
import { compact, number, usd, words } from "../format";
import type { Meta, TrainingDetail, TrainingRun } from "../types";

const FIELDS = [
  ["total_timesteps", "Environment steps", 1000], ["seed", "Seed", 1], ["n_envs", "Parallel environments", 1],
  ["learning_rate", "Learning rate", 0.00001], ["ent_coef", "Entropy bonus", 0.001], ["eval_every", "Evaluate every (steps)", 1000],
] as const;

function Launch({ meta, onLaunch }: { meta: Meta; onLaunch: (id: string) => void }) {
  const defaults = meta.training_defaults;
  const [form, setForm] = useState<Record<string, number | string>>({
    run_id: "", total_timesteps: 200000, seed: defaults.seed, n_envs: defaults.n_envs,
    learning_rate: defaults.learning_rate, ent_coef: defaults.ent_coef, eval_every: 50000,
  });
  const [problem, setProblem] = useState<string>();
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setProblem(undefined);
    try {
      await post("/api/training/runs", form);
      onLaunch(String(form.run_id));
    } catch (error) {
      setProblem((error as Error).message);
    }
  };
  return (
    <form onSubmit={submit} className="space-y-3">
      <Field label="Run name" hint="Letters, digits, - and _">
        <input className="field" required pattern="[A-Za-z0-9_\-]{1,64}" value={form.run_id}
          onChange={(e) => setForm({ ...form, run_id: e.target.value })} />
      </Field>
      <div className="grid grid-cols-2 gap-3">
        {FIELDS.map(([name, label, step]) => (
          <Field key={name} label={label}>
            <input className="field" type="number" required min={0} step={step === 1 ? 1 : "any"} value={form[name]}
              onChange={(e) => setForm({ ...form, [name]: e.target.value === "" ? "" : Number(e.target.value) })} />
          </Field>
        ))}
      </div>
      <Button type="submit" primary>Start training</Button>
      {problem && <Problem>{problem}</Problem>}
    </form>
  );
}

const tone = (status: string) =>
  status === "completed" ? "good" : status === "running" ? "warning" : status === "failed" ? "critical" : "neutral";

function RunDetail({ id }: { id: string }) {
  const { data: run, error, reload } = useFetch<TrainingDetail>(`/api/training/runs/${encodeURIComponent(id)}`, 3000);
  const [problem, setProblem] = useState<string>();
  if (error) return <Problem>{error}</Problem>;
  if (!run) return <Card><Empty>Loading run…</Empty></Card>;
  const last = run.rollouts.at(-1);
  const progress = Math.min(1, (last?.timesteps ?? 0) / run.total_timesteps);
  const steps = (v: number) => compact(v);
  const stop = () =>
    post(`/api/training/runs/${encodeURIComponent(id)}/stop`).then(reload, (e: Error) => setProblem(e.message));
  return (
    <div className="min-w-0 space-y-4">
      <Card title={run.run_id} aside={<Status tone={tone(run.status)}>{words(run.status)}</Status>}>
        <div role="progressbar" aria-label="Training progress" aria-valuenow={Math.round(100 * progress)} aria-valuemin={0} aria-valuemax={100}
          className="h-1.5 overflow-hidden rounded bg-raised">
          <div className="h-full bg-accent" style={{ width: `${100 * progress}%` }} />
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
          <span>{number(last?.timesteps ?? 0)} of {number(run.total_timesteps)} steps</span>
          <span>{number(last?.episodes ?? 0)} episodes</span>
          <span>{number((last?.elapsed_s ?? 0) / 60, 1)} min</span>
          {run.status === "running" && <Button onClick={stop}>Stop and save</Button>}
        </div>
        {problem && <div className="mt-3"><Problem>{problem}</Problem></div>}
      </Card>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Training episode reward" aside="Mean over episodes finished in each rollout">
          {run.rollouts.length ? (
            <LinePlot label="Mean episode reward by environment step" data={run.rollouts as never} x="timesteps" zero
              formatX={steps} formatY={(v) => number(v)} series={[{ key: "episode_reward", label: "Reward", color: "#338ced" }]} />
          ) : <Empty>Waiting for the first rollout.</Empty>}
        </Card>
        <Card title="Validation score" aside="P&L minus drawdown on held-out seeds, ± standard error">
          {run.evaluations.length ? (
            <LinePlot label="Validation score by environment step" data={run.evaluations as never} x="timesteps" zero
              formatX={steps} formatY={(v) => usd(v, 0)}
              series={[{ key: "score", label: "Score", color: "#338ced", error: "score_stderr" }]} />
          ) : <Empty>Waiting for the first evaluation.</Empty>}
        </Card>
        <Card title="Evaluations">
          <Table>
            <thead><tr><th>Steps</th><th className="num">Score</th><th className="num">P&L</th><th className="num">Drawdown</th><th className="num">RMS inventory</th></tr></thead>
            <tbody>{run.evaluations.toReversed().map((e) => (
              <tr key={e.timesteps}><td>{compact(e.timesteps)}</td><td className="num">{usd(e.score)}</td><td className="num">{usd(e.pnl)}</td>
                <td className="num">{usd(e.max_drawdown)}</td><td className="num">{number(e.inventory_rms, 1)}</td></tr>
            ))}</tbody>
          </Table>
        </Card>
        <Card title="Hyperparameters and checkpoints">
          <Table><tbody>{Object.entries(run.config ?? {}).map(([k, v]) => (
            <tr key={k}><td className="text-muted">{words(k)}</td><td className="num">{Array.isArray(v) ? v.join(", ") : String(v)}</td></tr>
          ))}</tbody></Table>
          <h3 className="mb-1 mt-4 text-xs text-muted">Checkpoints</h3>
          <ul className="font-mono text-xs leading-5">
            {run.has_model && <li>best.zip</li>}
            {run.checkpoints.map((c) => <li key={c}>{c}</li>)}
          </ul>
        </Card>
      </div>
    </div>
  );
}

export default function TrainingLab({ meta }: { meta: Meta }) {
  const { data: runs, error, reload } = useFetch<TrainingRun[]>("/api/training/runs", 3000);
  const [selected, setSelected] = useState<string>();
  const current = selected ?? runs?.[0]?.run_id;
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
      <div className="min-w-0 space-y-4">
        <Card title="New training run"><Launch meta={meta} onLaunch={(id) => { setSelected(id); void reload(); }} /></Card>
        <Card title="Runs">
          {error && <Problem>{error}</Problem>}
          {runs?.length === 0 && <Empty>No runs yet.</Empty>}
          <ul className="space-y-1">
            {runs?.map((r) => (
              <li key={r.run_id}>
                <button type="button" aria-pressed={r.run_id === current} onClick={() => setSelected(r.run_id)}
                  className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-md px-2.5 py-2 text-left hover:bg-raised ${r.run_id === current ? "bg-raised" : ""}`}>
                  <span className="truncate">{r.run_id}</span>
                  <span className="text-xs text-muted"><Status tone={tone(r.status)}>{words(r.status)}</Status></span>
                </button>
              </li>
            ))}
          </ul>
        </Card>
      </div>
      {current ? <RunDetail key={current} id={current} /> : <Card><Empty>Start a run to see its progress.</Empty></Card>}
    </div>
  );
}
