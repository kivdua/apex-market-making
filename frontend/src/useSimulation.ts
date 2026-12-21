import { useEffect, useRef, useState } from "react";
import type { RiskEvent, SimState, Tick, Trade } from "./types";

const MAX_TICKS = 1800;
const FLUSH_MS = 200; // at high replay speeds many ticks arrive per frame
const EMPTY: SimState = {
  status: "idle", strategy: null, scenario: null, seed: null, config: null, config_digest: null,
  speed: null, agent_version: null, error: null, metrics: null, experiment_id: null,
};

export interface Simulation {
  connected: boolean; state: SimState; ticks: Tick[]; latest: Tick | undefined;
  trades: Trade[]; riskEvents: RiskEvent[];
}
export type Feed = Omit<Simulation, "connected" | "latest">;
export const emptyFeed: Feed = { state: EMPTY, ticks: [], trades: [], riskEvents: [] };

export type Message =
  | ({ type: "state" } & SimState)
  | { type: "history"; ticks: Tick[] }
  | { type: "reset" }
  | ({ type: "tick" } & Tick);

/** Apply a batch of server messages.  Pure, so it can be tested without a socket. */
export function applyMessages(feed: Feed, messages: Message[]): Feed {
  let { state } = feed;
  let ticks = feed.ticks;
  let copied = false;
  for (const message of messages) {
    if (message.type === "state") {
      const { type: _type, ...rest } = message;
      state = rest;
    } else if (message.type === "history") {
      ticks = [...message.ticks];
      copied = true;
    } else if (message.type === "reset") {
      ticks = [];
      copied = true;
    } else {
      if (!copied) ticks = [...ticks];
      copied = true;
      ticks.push(message);
    }
  }
  if (ticks === feed.ticks) return { ...feed, state };
  ticks = ticks.slice(-MAX_TICKS);
  return {
    state,
    ticks,
    trades: ticks.slice(-300).flatMap((t) => t.trades).slice(-60).reverse(),
    riskEvents: ticks.flatMap((t) => t.risk_events).slice(-100).reverse(),
  };
}

export function useSimulation(): Simulation {
  const [feed, setFeed] = useState(emptyFeed);
  const [connected, setConnected] = useState(false);
  const pending = useRef<Message[]>([]);

  useEffect(() => {
    let socket: WebSocket | undefined;
    let retry: ReturnType<typeof setTimeout> | undefined;
    let closed = false;
    const connect = () => {
      const scheme = location.protocol === "https:" ? "wss" : "ws";
      socket = new WebSocket(`${scheme}://${location.host}/ws/simulation`);
      socket.onopen = () => setConnected(true);
      socket.onmessage = (event) => {
        const message = JSON.parse(event.data);
        // "overflow" means we fell behind; reconnecting brings the full history again.
        if (message.type === "overflow") socket?.close();
        else pending.current.push(message);
      };
      socket.onclose = () => {
        setConnected(false);
        if (!closed) retry = setTimeout(connect, 1000);
      };
    };
    connect();
    const flush = setInterval(() => {
      if (!pending.current.length) return;
      const batch = pending.current;
      pending.current = [];
      setFeed((current) => applyMessages(current, batch));
    }, FLUSH_MS);
    return () => {
      closed = true;
      clearTimeout(retry);
      clearInterval(flush);
      socket?.close();
    };
  }, []);

  return { connected, ...feed, latest: feed.ticks.at(-1) };
}
