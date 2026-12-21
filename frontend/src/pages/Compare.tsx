import { useMemo, useState } from "react";
import { useFetch } from "../api";
import { EstimateBars, LinePlot } from "../components/charts";
import { Card, Empty, Field, Status, StrategyName, Table } from "../components/ui";
import { METRICS, STRATEGY, clock, number, usd, words } from "../format";
import type { Comparison, Curve } from "../types";

type Row = Record<string, number | undefined>;

/** Curves share a time grid, so they can be merged by position. */
export function mergeCurves(curves: Curve[]): { equity: Row[]; drawdown: Row[] } {
  const equity = (curves[0]?.t ?? []).map((t, i) => ({ t, ...Object.fromEntries(curves.map((c) => [c.strategy, c.pnl[i]])) }));
  const peaks = new Map<string, number>();
  const drawdown = (curves[0]?.t ?? []).map((t, i) => ({
    t,
    ...Object.fromEntries(curves.map((c) => {
      const value = c.pnl[i] ?? 0;
      const peak = Math.max(peaks.get(c.strategy) ?? 0, value);
      peaks.set(c.strategy, peak);
      return [c.strategy, value - peak];
    })),
  }));
  return { equity, drawdown };
}

/** Widen a range outwards to a round step, so the axis ticks are round numbers. */
export function niceDomain(low: number, high: number): [number, number] {
  const raw = (high - low) / 4 || 1;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw)!;
  return [Math.floor(low / step) * step, Math.ceil(high / step) * step];
}

const VERDICT = { supported: "good", contradicted: "critical", inconclusive: "neutral" } as const;

export default function Compare() {
  const { data, error } = useFetch<Comparison>("/api/comparison");
  const [scenario, setScenario] = useState("normal");
  const [metric, setMetric] = useState("sharpe");
  const curves = useMemo(() => data?.curves.filter((c) => c.scenario === scenario) ?? [], [data, scenario]);
  const merged = useMemo(() => mergeCurves(curves), [curves]);
  if (error) return <Card><Empty>{error}</Empty></Card>;
  if (!data) return <Card><Empty>Loading results…</Empty></Card>;
  const cell = (s: string, k: string) => data.table.find((r) => r.scenario === s && r.strategy === k)?.metrics;
  const info = METRICS[metric]!;
  // One scale for all six panels, otherwise their bar heights could not be compared.
  const all = data.table.flatMap(({ metrics }) => {
    const e = metrics[metric];
    return e?.mean == null ? [] : [e.ci_low ?? e.mean, e.ci_high ?? e.mean, e.mean];
  });
  const domain = niceDomain(Math.min(0, ...all), Math.max(0, ...all));
  const series = data.strategies.map((s) => ({ key: s, label: STRATEGY[s].label, color: STRATEGY[s].color }));
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <div className="w-56"><Field label="Scenario">
          <select className="field" value={scenario} onChange={(e) => setScenario(e.target.value)}>
            {data.scenarios.map((s) => <option key={s} value={s}>{words(s)}</option>)}
          </select></Field></div>
        <div className="w-56"><Field label="Metric across scenarios">
          <select className="field" value={metric} onChange={(e) => setMetric(e.target.value)}>
            {Object.entries(METRICS).map(([k, m]) => <option key={k} value={k}>{m.label}</option>)}
          </select></Field></div>
        <p className="pb-2 text-xs text-muted">
          {data.seeds.length} unseen seeds per strategy and scenario. Every strategy saw the same markets.
        </p>
      </div>
      <Card title={`Trading statistics: ${words(scenario)}`} aside="Mean and 95% bootstrap confidence interval">
        <Table>
          <thead><tr><th>Metric</th>{data.strategies.map((s) => <th key={s} className="num"><StrategyName id={s} /></th>)}</tr></thead>
          <tbody>{Object.entries(METRICS).map(([key, m]) => (
            <tr key={key}>
              <td className="text-muted">{m.label}</td>
              {data.strategies.map((s) => {
                const e = cell(scenario, s)?.[key];
                return (
                  <td key={s} className="num">{m.format(e?.mean)}
                    {e && e.ci_low != null && e.ci_low !== e.ci_high && <span className="block text-xs text-muted">{m.format(e.ci_low)} to {m.format(e.ci_high)}</span>}
                  </td>
                );
              })}
            </tr>
          ))}</tbody>
        </Table>
      </Card>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Equity curves" aside={`One example session, seed ${curves[0]?.seed ?? "–"}`}>
          <LinePlot label="Profit by strategy" data={merged.equity} x="t" zero formatX={clock} formatY={(v) => usd(v, 0)} series={series} height={260} />
        </Card>
        <Card title="Drawdown" aside="Distance below the running peak, same session">
          <LinePlot label="Drawdown by strategy" data={merged.drawdown} x="t" formatX={clock} formatY={(v) => usd(v, 0)} series={series} height={260} />
        </Card>
      </div>
      <Card title={`${info.label} by scenario`} aside={info.better ? `Mean with 95% interval, ${info.better} is better` : "Mean with 95% interval"}>
        <div className="grid gap-x-4 gap-y-6 md:grid-cols-2 xl:grid-cols-3">
          {data.scenarios.map((s) => (
            <div key={s} className="min-w-0">
              <h3 className="mb-1 text-xs text-muted">{words(s)}</h3>
              <EstimateBars label={`${info.label}, ${words(s)}`} format={info.format} domain={domain}
                data={data.strategies.flatMap((k) => {
                  const e = cell(s, k)?.[metric];
                  if (e?.mean == null) return [];
                  return [{ name: STRATEGY[k].label.replace("Hybrid RL-MPC", "Hybrid"), color: STRATEGY[k].color, value: e.mean, low: e.ci_low ?? e.mean, high: e.ci_high ?? e.mean }];
                })} />
            </div>
          ))}
        </div>
      </Card>
      <Card title="Hypothesis tests" aside="Paired by seed, Wilcoxon signed-rank with Holm correction">
        <Table>
          <thead><tr><th>Claim about the hybrid</th><th>Scenario</th><th>Against</th><th>Result</th><th className="num">Hybrid</th><th className="num">Other</th><th className="num">Difference (95% CI)</th><th className="num">Adjusted p</th></tr></thead>
          <tbody>{data.hypotheses.map((h) => (
            <tr key={h.hypothesis + h.scope + h.against}>
              <td className="!whitespace-normal">{h.hypothesis}: {h.claim}</td>
              <td>{words(h.scope)}</td><td>{STRATEGY[h.against].label}</td>
              <td><Status tone={VERDICT[h.verdict]}>{words(h.verdict)}</Status></td>
              <td className="num">{number(h.hybrid_mean, 2)}</td><td className="num">{number(h.other_mean, 2)}</td>
              <td className="num">{number(h.difference, 2)} ({number(h.ci_low, 2)} to {number(h.ci_high, 2)})</td>
              <td className="num">{h.p_holm < 0.001 ? "<0.001" : number(h.p_holm, 3)}</td>
            </tr>
          ))}</tbody>
        </Table>
      </Card>
    </div>
  );
}
