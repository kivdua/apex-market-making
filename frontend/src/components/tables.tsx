import { clock, number, price, words } from "../format";
import type { RiskEvent, Trade } from "../types";
import { Empty, Status, Table } from "./ui";

export function RiskEvents({ events }: { events: RiskEvent[] }) {
  if (!events.length) return <Empty>No risk interventions yet.</Empty>;
  return (
    <Table>
      <thead><tr><th>Time</th><th>Action</th><th>Rule</th><th>Detail</th></tr></thead>
      <tbody>
        {events.map((e, i) => (
          <tr key={`${e.t}-${i}`}>
            <td className="text-muted">{clock(e.t)}</td>
            <td><Status tone={e.action === "suspend" ? "critical" : e.action === "resume" ? "good" : "warning"}>{words(e.action)}</Status></td>
            <td>{words(e.rule)}</td>
            <td className="max-w-80 truncate text-muted" title={e.detail}>{e.detail}</td>
          </tr>
        ))}
      </tbody>
    </Table>
  );
}

/** `own`: the list already holds only APEX trades, so the marker column is redundant. */
export function Trades({ trades, own }: { trades: Trade[]; own?: boolean }) {
  if (!trades.length) return <Empty>{own ? "No fills yet." : "No trades yet."}</Empty>;
  return (
    <Table>
      <thead><tr><th>Time</th><th>Taker side</th><th className="num">Price</th><th className="num">Shares</th>{!own && <th>APEX</th>}</tr></thead>
      <tbody>
        {trades.map((t, i) => (
          <tr key={`${t.t}-${i}`}>
            <td className="text-muted">{clock(t.t)}</td>
            <td>{t.side > 0 ? "Buy" : "Sell"}</td>
            <td className="num">{price(t.price)}</td>
            <td className="num">{number(t.quantity)}</td>
            {!own && <td>{t.apex ? "Filled" : ""}</td>}
          </tr>
        ))}
      </tbody>
    </Table>
  );
}
