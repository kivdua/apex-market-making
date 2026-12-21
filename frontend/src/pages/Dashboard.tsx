import { LinePlot } from "../components/charts";
import { RiskEvents, Trades } from "../components/tables";
import { Card, Empty, Problem, Stat, Status, StrategyName, riskTone, simTone } from "../components/ui";
import { clock, number, price, usd, words } from "../format";
import type { Simulation } from "../useSimulation";

const money = (v: number) => usd(v, 0);

export default function Dashboard({ sim }: { sim: Simulation }) {
  const { state, latest, ticks } = sim;
  const limit = state.config?.risk.max_inventory;
  return (
    <div className="space-y-4">
      {state.error && <Problem>{state.error}</Problem>}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="System" value={<Status tone={simTone(state.status)}>{words(state.status)}</Status>}
          note={state.scenario ? `${words(state.scenario.name)}, ${clock(latest?.t)} of ${clock(state.config?.session.horizon_s)}` : "Start a session in Agent control"} />
        <Stat label="Agent" value={state.strategy ? <StrategyName id={state.strategy} /> : "None"} note={state.agent_version && `Version ${state.agent_version}`} />
        <Stat label="Portfolio value" value={usd(latest?.equity)} note={latest && `Cash ${usd(latest.cash)}`} />
        <Stat label="Profit and loss" value={usd(latest?.pnl)} note={latest && `Unrealised ${usd(latest.unrealised)}`} />
        <Stat label="Maximum drawdown" value={usd(latest?.max_drawdown)} note={state.config && `Limit ${usd(state.config.risk.max_drawdown / 100)}`} />
        <Stat label="Inventory" value={latest ? `${number(latest.inventory)} shares` : "–"} note={limit && `Limit ±${number(limit)}`} />
        <Stat label="Best bid / ask" value={latest ? `${price(latest.bid)} / ${price(latest.ask)}` : "–"} note={latest && `Spread ${number(latest.spread)}¢`} />
        <Stat label="Risk engine" value={<Status tone={riskTone(latest?.risk_state)}>{latest ? words(latest.risk_state) : "Idle"}</Status>}
          note={latest && `${number(latest.violations)} violations blocked`} />
      </div>
      {latest ? (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card title="Profit and loss">
            <LinePlot label="Profit and loss over the session" data={ticks as never} x="t" zero formatX={clock} formatY={money}
              series={[{ key: "pnl", label: "P&L", color: "#338ced", area: true }]} />
          </Card>
          <Card title="Inventory" aside="Shares held">
            <LinePlot label="Inventory over the session" data={ticks as never} x="t" zero formatX={clock} formatY={(v) => number(v)}
              limits={limit ? [{ value: limit, label: `Limit ${limit}` }, { value: -limit, label: `Limit −${limit}` }] : []}
              series={[{ key: "inventory", label: "Inventory", color: "#338ced", step: true }]} />
          </Card>
          <Card title="Recent APEX fills" aside={`${number(latest.fills)} fills from ${number(latest.orders_sent)} orders`}>
            <Trades own trades={ticks.slice(-600).flatMap((t) => t.trades).filter((t) => t.apex).slice(-8).reverse()} />
          </Card>
          <Card title="Recent risk events"><RiskEvents events={sim.riskEvents.slice(0, 8)} /></Card>
        </div>
      ) : (
        <Card><Empty>No session is running. Choose an agent and a scenario in Agent control to start one.</Empty></Card>
      )}
    </div>
  );
}
