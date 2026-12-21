import type { Strategy } from "./types";

export const STRATEGY: Record<Strategy, { label: string; color: string }> = {
  rule: { label: "Rule-based", color: "#338ced" },
  ppo: { label: "PPO", color: "#e76624" },
  mpc: { label: "MPC", color: "#00a888" },
  hybrid: { label: "Hybrid RL-MPC", color: "#d28e05" },
};

type Num = number | null | undefined;
const missing = (x: Num): x is null | undefined => x == null || !Number.isFinite(x);

export const number = (x: Num, digits = 0) =>
  missing(x) ? "–" : x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }).replace("-", "−");
export const usd = (x: Num, digits = 2) =>
  missing(x) ? "–" : `${x < 0 ? "−" : ""}$${number(Math.abs(x), digits)}`;
/** The simulator quotes in cents. */
export const price = (cents: Num) => (missing(cents) ? "–" : `$${number(cents / 100, 2)}`);
export const percent = (x: Num, digits = 1) => (missing(x) ? "–" : `${number(100 * x, digits)}%`);
export const clock = (seconds: Num) => {
  if (missing(seconds)) return "–";
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};
export const words = (id: string) => (id.charAt(0).toUpperCase() + id.slice(1)).replaceAll("_", " ");
export const compact = (x: number) =>
  Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(x);

export interface MetricInfo { label: string; format: (x: Num) => string; better?: "higher" | "lower" }
export const METRICS: Record<string, MetricInfo> = {
  pnl: { label: "P&L", format: usd, better: "higher" },
  sharpe: { label: "Session Sharpe", format: (x) => number(x, 2), better: "higher" },
  max_drawdown: { label: "Max drawdown", format: usd, better: "lower" },
  inventory_rms: { label: "RMS inventory (shares)", format: (x) => number(x, 1), better: "lower" },
  inventory_max_abs: { label: "Peak inventory (shares)", format: (x) => number(x), better: "lower" },
  time_near_limit: { label: "Time near inventory limit", format: percent, better: "lower" },
  fill_rate: { label: "Fill rate", format: percent },
  spread_captured: { label: "Spread captured (¢/share)", format: (x) => number(x, 2), better: "higher" },
  adverse_selection: { label: "Adverse selection (¢/share)", format: (x) => number(x, 2), better: "lower" },
  cancel_rate: { label: "Cancel rate", format: percent },
  latency_ms_mean: { label: "Execution latency (ms)", format: (x) => number(x, 1), better: "lower" },
  risk_violations: { label: "Risk violations", format: (x) => number(x, 1), better: "lower" },
  inventory_breaches: { label: "Inventory limit breaches", format: (x) => number(x, 2), better: "lower" },
  suspended: { label: "Sessions suspended", format: percent, better: "lower" },
  volume: { label: "Volume (shares)", format: (x) => number(x) },
  fees: { label: "Fees", format: usd },
};
