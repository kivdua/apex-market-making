import { LinePlot, type Series } from "../components/charts";
import { Trades } from "../components/tables";
import { Card, Empty, Stat } from "../components/ui";
import { clock, number, percent, price } from "../format";
import type { Level } from "../types";
import type { Simulation } from "../useSimulation";

const QUOTES: Series[] = [
  { key: "mid", label: "Market mid price", color: "#338ced" },
  { key: "quote_bid", label: "APEX bid", color: "#00a888", step: true },
  { key: "quote_ask", label: "APEX ask", color: "#e76624", step: true },
];

export function Depth({ bids, asks, own }: { bids: Level[]; asks: Level[]; own: (number | null)[] }) {
  const rows = [
    ...asks.slice(0, 8).reverse().map((l) => ({ side: "Ask", level: l, color: "#e76624" })),
    ...bids.slice(0, 8).map((l) => ({ side: "Bid", level: l, color: "#00a888" })),
  ];
  const largest = Math.max(1, ...rows.map((r) => r.level[1]));
  return (
    <table className="w-full text-xs">
      <thead><tr><th>Side</th><th className="num">Price</th><th className="num">Shares</th><th className="w-1/2">Depth</th></tr></thead>
      <tbody>
        {rows.map(({ side, level: [at, size], color }) => (
          <tr key={side + at}>
            <td className="!py-1 text-muted">{side}</td>
            <td className="num !py-1">{price(at)}</td>
            <td className="num !py-1">{number(size)}</td>
            <td className="!py-1">
              <span className="flex items-center gap-2">
                <span className="h-3 rounded-r" style={{ width: `${(75 * size) / largest}%`, background: color }} />
                {own.includes(at) && <span className="text-muted">APEX</span>}
              </span>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function LiveMarket({ sim }: { sim: Simulation }) {
  const { latest, ticks } = sim;
  if (!latest) return <Card><Empty>The market is idle. Start a session in Agent control.</Empty></Card>;
  const recent = ticks.slice(-600) as never;
  const small = (title: string, key: string, format: (v: number) => string, zero = false) => (
    <Card title={title}>
      <LinePlot label={title} data={recent} x="t" height={140} formatX={clock} formatY={format} zero={zero}
        series={[{ key, label: title, color: "#338ced" }]} />
    </Card>
  );
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <Stat label="Best bid" value={price(latest.bid)} />
        <Stat label="Best ask" value={price(latest.ask)} />
        <Stat label="Spread" value={`${number(latest.spread)}¢`} />
        <Stat label="Order book imbalance" value={percent(latest.imbalance, 0)} />
        <Stat label="Realised volatility" value={`${number(latest.volatility, 2)}¢/√s`} />
        <Stat label="Data age" value={`${number(latest.data_age_s, 2)} s`} />
      </div>
      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Price and APEX quotes" aside="Last 10 simulated minutes" className="xl:col-span-2">
          <LinePlot label="Mid price with the agent's quotes" data={recent} x="t" height={365} formatX={clock} formatY={price} series={QUOTES} />
        </Card>
        <Card title="Order book"><Depth bids={latest.bids} asks={latest.asks} own={[latest.quote_bid, latest.quote_ask]} /></Card>
      </div>
      <div className="grid gap-4 md:grid-cols-3">
        {small("Spread (¢)", "spread", (v) => number(v))}
        {small("Order book imbalance", "imbalance", (v) => percent(v, 0), true)}
        {small("Realised volatility (¢/√s)", "volatility", (v) => number(v, 1))}
      </div>
      <Card title="Recent trades"><Trades trades={sim.trades.slice(0, 15)} /></Card>
    </div>
  );
}
