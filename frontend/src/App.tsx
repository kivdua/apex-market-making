import { useEffect, useState } from "react";
import { useFetch } from "./api";
import { Problem, Status } from "./components/ui";
import Compare from "./pages/Compare";
import ControlCentre from "./pages/ControlCentre";
import Dashboard from "./pages/Dashboard";
import History from "./pages/History";
import LiveMarket from "./pages/LiveMarket";
import TrainingLab from "./pages/TrainingLab";
import type { Meta } from "./types";
import { useSimulation } from "./useSimulation";

const PAGES = {
  dashboard: "Dashboard", market: "Live market", control: "Agent control",
  training: "Training lab", compare: "Strategy comparison", history: "Experiment history",
} as const;
type Page = keyof typeof PAGES;
const pageFromHash = (): Page => {
  const name = location.hash.slice(1);
  return name in PAGES ? (name as Page) : "dashboard";
};

export default function App() {
  const [page, setPage] = useState(pageFromHash);
  const sim = useSimulation();
  const { data: meta, error } = useFetch<Meta>("/api/meta", 10000);
  useEffect(() => {
    const sync = () => setPage(pageFromHash());
    addEventListener("hashchange", sync);
    return () => removeEventListener("hashchange", sync);
  }, []);
  return (
    <div className="min-h-screen md:flex">
      <nav aria-label="Main" className="border-line bg-surface md:sticky md:top-0 md:h-screen md:w-52 md:shrink-0 md:border-r">
        <div className="px-5 pb-4 pt-5">
          <div className="text-lg font-semibold tracking-wide">APEX</div>
          <div className="text-xs text-muted">Simulation research platform</div>
        </div>
        <ul className="flex overflow-x-auto px-2 pb-2 md:block md:space-y-0.5">
          {Object.entries(PAGES).map(([id, label]) => (
            <li key={id}>
              <a href={`#${id}`} aria-current={page === id ? "page" : undefined}
                className={`block whitespace-nowrap rounded-md px-3 py-2 text-sm ${page === id ? "bg-raised font-medium" : "text-muted hover:text-ink"}`}>
                {label}
              </a>
            </li>
          ))}
        </ul>
      </nav>
      <main className="min-w-0 flex-1 p-4 md:p-6">
        <header className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h1 className="text-xl font-semibold">{PAGES[page]}</h1>
          <span className="text-xs text-muted">
            <Status tone={sim.connected ? "good" : "critical"}>{sim.connected ? "Connected to simulator" : "Disconnected, retrying"}</Status>
          </span>
        </header>
        {error && <div className="mb-4"><Problem>Cannot reach the APEX server: {error}</Problem></div>}
        {page === "dashboard" && <Dashboard sim={sim} />}
        {page === "market" && <LiveMarket sim={sim} />}
        {page === "control" && meta && <ControlCentre sim={sim} meta={meta} />}
        {page === "training" && meta && <TrainingLab meta={meta} />}
        {page === "compare" && <Compare />}
        {page === "history" && <History />}
      </main>
    </div>
  );
}
