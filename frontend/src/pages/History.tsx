import { useState } from "react";
import { useFetch } from "../api";
import { LinePlot } from "../components/charts";
import { RiskEvents } from "../components/tables";
import { Card, Empty, Problem, StrategyName, Table } from "../components/ui";
import { METRICS, clock, number, usd, words } from "../format";
import type { Experiment, ExperimentDetail } from "../types";

const link = "rounded-md border border-line bg-raised px-3.5 py-1.5 text-sm font-medium text-ink hover:border-muted";

function Detail({ id }: { id: string }) {
  const { data, error } = useFetch<ExperimentDetail>(`/api/experiments/${id}`);
  if (error) return <Problem>{error}</Problem>;
  if (!data) return <Card><Empty>Loading experiment…</Empty></Card>;
  const s = data.series;
  const rows = (s.t ?? []).map((t, i) => ({ t, pnl: s.pnl?.[i], inventory: s.inventory?.[i] }));
  return (
    <div className="space-y-4">
      <Card title={`Experiment ${data.id}`} aside={<a className={link} href={`/api/experiments/${data.id}/series.csv`}>Export series (CSV)</a>}>
        <dl className="grid grid-cols-2 gap-3 text-sm md:grid-cols-4">
          {[["Seed", String(data.seed)], ["Agent version", data.agent_version], ["Configuration", data.config_digest],
            ["Checkpoint", data.checkpoint?.split("/").slice(-2).join("/") ?? "None"]].map(([k, v]) => (
            <div key={k} className="min-w-0"><dt className="text-xs text-muted">{k}</dt><dd className="truncate font-mono text-xs leading-6" title={v}>{v}</dd></div>
          ))}
        </dl>
      </Card>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Profit and loss">
          <LinePlot label="Profit and loss" data={rows} x="t" zero formatX={clock} formatY={(v) => usd(v, 0)} series={[{ key: "pnl", label: "P&L", color: "#338ced", area: true }]} />
        </Card>
        <Card title="Inventory">
          <LinePlot label="Inventory" data={rows} x="t" zero formatX={clock} formatY={(v) => number(v)} series={[{ key: "inventory", label: "Inventory", color: "#338ced", step: true }]} />
        </Card>
        <Card title="Results"><Table><tbody>{Object.entries(METRICS).map(([k, m]) => (
          <tr key={k}><td className="text-muted">{m.label}</td><td className="num">{m.format(Number(data.metrics[k] ?? NaN))}</td></tr>
        ))}</tbody></Table></Card>
        <Card title="Log" aside={`${data.log.length} risk events`}>
          <div className="max-h-96 overflow-y-auto"><RiskEvents events={data.log.slice(0, 300)} /></div>
        </Card>
      </div>
      <Card title="Full configuration">
        <pre className="max-h-80 overflow-auto font-mono text-xs leading-5 text-muted">{JSON.stringify(data.config, null, 2)}</pre>
      </Card>
    </div>
  );
}

export default function History() {
  const { data, error } = useFetch<Experiment[]>("/api/experiments", 5000);
  const [selected, setSelected] = useState<string>();
  const current = selected ?? data?.[0]?.id;
  return (
    <div className="space-y-4">
      <Card title="Experiments" aside={<a className={link} href="/api/experiments.csv">Export all (CSV)</a>}>
        {error && <Problem>{error}</Problem>}
        {data?.length === 0 && <Empty>Finished sessions are saved here automatically.</Empty>}
        {!!data?.length && (
          <div className="max-h-96 overflow-y-auto">
            <Table>
              <thead><tr><th>Finished</th><th>Agent</th><th>Scenario</th><th className="num">Seed</th><th className="num">P&L</th><th className="num">Drawdown</th><th className="num">Sharpe</th><th>Status</th></tr></thead>
              <tbody>{data.map((e) => (
                <tr key={e.id} className={e.id === current ? "bg-raised" : ""}>
                  <td><button type="button" className="cursor-pointer text-accent hover:underline" onClick={() => setSelected(e.id)}>{new Date(e.created_at * 1000).toLocaleString()}</button></td>
                  <td><StrategyName id={e.strategy} /></td><td>{words(e.scenario)}</td><td className="num">{e.seed}</td>
                  <td className="num">{usd(e.metrics.pnl as number)}</td><td className="num">{usd(e.metrics.max_drawdown as number)}</td>
                  <td className="num">{number(e.metrics.sharpe as number, 2)}</td><td>{words(e.status)}</td>
                </tr>
              ))}</tbody>
            </Table>
          </div>
        )}
      </Card>
      {current && <Detail key={current} id={current} />}
    </div>
  );
}
