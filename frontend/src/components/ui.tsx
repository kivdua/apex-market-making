import type { ButtonHTMLAttributes, ReactNode } from "react";
import { STRATEGY } from "../format";
import type { SimStatus, Strategy } from "../types";

export function Card({ title, aside, children, className = "" }: {
  title?: string; aside?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section aria-label={title} className={`min-w-0 rounded-lg border border-line bg-surface p-4 ${className}`}>
      {title && (
        <header className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold">{title}</h2>
          {aside && <div className="text-xs text-muted">{aside}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="min-w-0 rounded-lg border border-line bg-surface px-4 py-3">
      <div className="text-xs text-muted">{label}</div>
      <div className="mt-1 truncate text-xl font-semibold">{value}</div>
      {note && <div className="mt-0.5 truncate text-xs text-muted">{note}</div>}
    </div>
  );
}

export function Button({ primary, className = "", ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { primary?: boolean }) {
  const tone = primary ? "bg-[#2370cd] text-white hover:bg-[#257de0]" : "border border-line bg-raised hover:border-muted";
  return (
    <button type="button" {...props}
      className={`cursor-pointer rounded-md px-3.5 py-1.5 text-sm font-medium disabled:cursor-not-allowed disabled:opacity-40 ${tone} ${className}`} />
  );
}

export function Field({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="block min-w-0">
      <span className="mb-1 block text-xs text-muted">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-muted">{hint}</span>}
    </label>
  );
}

type Tone = "good" | "warning" | "critical" | "neutral";
const TONES: Record<Tone, [icon: string, color: string]> = {
  good: ["●", "text-good"], warning: ["▲", "text-warning"], critical: ["■", "text-critical"], neutral: ["○", "text-muted"],
};
/** Shape and words carry the status, colour only reinforces it. */
export function Status({ tone, children }: { tone: Tone; children: ReactNode }) {
  const [icon, color] = TONES[tone];
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
      <span aria-hidden className={`text-[10px] ${color}`}>{icon}</span>
      {children}
    </span>
  );
}

export const simTone = (status: SimStatus): Tone =>
  status === "running" || status === "completed" ? "good"
    : status === "failed" ? "critical"
    : status === "idle" || status === "stopped" ? "neutral" : "warning";
export const riskTone = (state: string | undefined): Tone =>
  state === undefined ? "neutral" : state === "normal" ? "good" : state === "suspended" ? "critical" : "warning";

export function StrategyName({ id }: { id: Strategy }) {
  return (
    <span className="inline-flex items-center gap-2 whitespace-nowrap">
      <span aria-hidden className="h-2.5 w-2.5 rounded-sm" style={{ background: STRATEGY[id].color }} />
      {STRATEGY[id].label}
    </span>
  );
}

export const Empty = ({ children }: { children: ReactNode }) => (
  <p className="py-8 text-center text-sm text-muted">{children}</p>
);

export const Problem = ({ children }: { children: ReactNode }) => (
  <p role="alert" className="rounded-md border border-critical/50 bg-critical/10 px-3 py-2 text-sm">{children}</p>
);

export const Table = ({ children }: { children: ReactNode }) => (
  <div className="overflow-x-auto"><table className="w-full text-sm">{children}</table></div>
);
