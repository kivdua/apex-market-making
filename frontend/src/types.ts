export type Strategy = "rule" | "ppo" | "mpc" | "hybrid";
export type SimStatus =
  | "idle" | "starting" | "running" | "paused" | "completed" | "stopped" | "failed";
export type Metrics = Record<string, number | boolean | null>;

export interface Trade { t: number; price: number; quantity: number; side: 1 | -1; apex: boolean }
export interface RiskEvent { t: number; rule: string; action: string; detail: string; violation: boolean }
export type Level = [price: number, size: number];

export interface Tick {
  step: number; t: number;
  bid: number | null; ask: number | null; mid: number; spread: number; microprice: number;
  imbalance: number; volatility: number; flow_imbalance: number; trade_intensity: number;
  bids: Level[]; asks: Level[];
  quote_bid: number | null; quote_ask: number | null;
  decision: { label: string; bid_size: number; ask_size: number; reduce: number } & Record<string, unknown>;
  inventory: number; cash: number; equity: number; pnl: number; unrealised: number;
  drawdown: number; max_drawdown: number; risk_state: string; data_age_s: number;
  cancels: number; orders_sent: number; fills: number; violations: number;
  trades: Trade[]; risk_events: RiskEvent[];
}

export interface Scenario { name: string; description: string }
export interface ApexConfig {
  session: { horizon_s: number; initial_cash: number };
  risk: {
    max_inventory: number; max_order_size: number; max_open_exposure: number;
    max_drawdown: number; max_data_age_s: number;
  };
}

export interface SimState {
  status: SimStatus; strategy: Strategy | null; scenario: Scenario | null; seed: number | null;
  config: ApexConfig | null; config_digest: string | null; speed: number | null;
  agent_version: string | null; error: string | null; metrics: Metrics | null;
  experiment_id: string | null;
}

export interface TrainingConfig {
  total_timesteps: number; n_envs: number; seed: number; learning_rate: number;
  ent_coef: number; eval_every: number; [key: string]: unknown;
}

export interface Meta {
  strategies: { id: Strategy; available: boolean }[];
  scenarios: Scenario[]; actions: string[]; trained_runs: string[]; default_checkpoint: boolean;
  config: ApexConfig; training_defaults: TrainingConfig;
}

export interface TrainingRun {
  run_id: string; status: string; started_at: number; total_timesteps: number; has_model: boolean;
}
export interface Rollout {
  timesteps: number; episodes: number; episode_reward: number | null; elapsed_s: number;
  entropy_loss: number | null; explained_variance: number | null; approx_kl: number | null;
}
export interface Evaluation {
  timesteps: number; score: number; score_stderr: number; pnl: number; max_drawdown: number;
  inventory_rms: number;
}
export interface TrainingDetail extends TrainingRun {
  config: TrainingConfig | null; rollouts: Rollout[]; evaluations: Evaluation[]; checkpoints: string[];
}

export interface Estimate { mean: number | null; sd: number | null; ci_low: number | null; ci_high: number | null; n: number }
export interface HypothesisTest {
  hypothesis: string; claim: string; scope: string; against: Strategy; hybrid_mean: number;
  other_mean: number; difference: number; ci_low: number; ci_high: number; p_holm: number;
  n: number; verdict: "supported" | "contradicted" | "inconclusive";
}
export interface Curve {
  strategy: Strategy; scenario: string; seed: number; t: number[]; pnl: number[]; inventory: number[]; mid: number[];
}
export interface Comparison {
  strategies: Strategy[]; scenarios: string[]; seeds: number[]; config_digest: string;
  table: { scenario: string; strategy: Strategy; metrics: Record<string, Estimate> }[];
  hypotheses: HypothesisTest[]; curves: Curve[];
}

export interface Experiment {
  id: string; created_at: number; status: string; strategy: Strategy; scenario: string; seed: number;
  agent_version: string; checkpoint: string | null; config_digest: string; metrics: Metrics;
}
export interface ExperimentDetail extends Experiment {
  config: unknown; series: Record<string, number[]>; log: RiskEvent[];
}
