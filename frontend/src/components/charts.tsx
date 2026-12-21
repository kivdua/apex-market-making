import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, ErrorBar, Line, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

const GRID = "#2a2f37";
const INK = "#9ba3af";
const axis = { stroke: GRID, tick: { fill: INK, fontSize: 11 }, tickLine: false } as const;
const tooltip = {
  contentStyle: { background: "#1d2127", border: `1px solid ${GRID}`, borderRadius: 6, fontSize: 12 },
  itemStyle: { color: "#e9ebee" },
  labelStyle: { color: INK },
  isAnimationActive: false,
} as const;

export interface Series { key: string; label: string; color: string; step?: boolean; area?: boolean; error?: string }
type Row = Record<string, number | null | undefined>;

/** Keep charts fast: at most `limit` evenly spaced rows, always including the last. */
export function thin<T>(rows: T[], limit = 500): T[] {
  if (rows.length <= limit) return rows;
  const stride = Math.ceil(rows.length / limit);
  return rows.filter((_, i) => (rows.length - 1 - i) % stride === 0);
}

export function Legend({ series }: { series: Series[] }) {
  return (
    <ul className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
      {series.map((s) => (
        <li key={s.key} className="flex items-center gap-1.5">
          <span aria-hidden className="h-0.5 w-4 rounded" style={{ background: s.color }} />
          {s.label}
        </li>
      ))}
    </ul>
  );
}

export function LinePlot({ data, x, series, height = 220, formatX, formatY, zero, limits = [], label }: {
  data: Row[]; x: string; series: Series[]; height?: number; label: string;
  formatX: (v: number) => string; formatY: (v: number) => string;
  zero?: boolean; limits?: { value: number; label: string }[];
}) {
  return (
    <figure aria-label={label}>
      {series.length > 1 && <Legend series={series} />}
      <ResponsiveContainer width="100%" height={height}>
        <ComposedChart data={thin(data)} margin={{ top: 6, right: 8, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis {...axis} dataKey={x} type="number" domain={["dataMin", "dataMax"]} tickFormatter={formatX} minTickGap={40} />
          <YAxis {...axis} axisLine={false} width={72} domain={["auto", "auto"]} tickFormatter={formatY} />
          <Tooltip {...tooltip} labelFormatter={(v) => formatX(Number(v))} formatter={(v) => (v == null ? "–" : formatY(Number(v)))} />
          {zero && <ReferenceLine y={0} stroke={INK} strokeOpacity={0.5} />}
          {limits.map((l) => (
            <ReferenceLine key={l.label} y={l.value} stroke={INK} strokeWidth={1.5} strokeDasharray="6 4" ifOverflow="extendDomain"
              label={{ value: l.label, fill: INK, fontSize: 11, position: l.value < 0 ? "insideBottomRight" : "insideTopRight" }} />
          ))}
          {series.map((s) => {
            const shared = {
              dataKey: s.key, name: s.label, stroke: s.color, strokeWidth: 2, dot: false,
              type: s.step ? "stepAfter" : "linear", isAnimationActive: false,
            } as const;
            return s.area
              ? <Area key={s.key} {...shared} fill={s.color} fillOpacity={0.1} />
              : (
                <Line key={s.key} {...shared} dot={s.error ? { r: 4, fill: s.color, strokeWidth: 0 } : false}>
                  {s.error && <ErrorBar dataKey={s.error} stroke={INK} strokeWidth={1.5} width={4} />}
                </Line>
              );
          })}
        </ComposedChart>
      </ResponsiveContainer>
    </figure>
  );
}

export interface EstimateBar { name: string; value: number; low: number; high: number; color: string }

/** One bar per strategy with its 95% interval. */
export function EstimateBars({ data, domain, format, label, height = 200 }: {
  data: EstimateBar[]; domain: [number, number]; format: (v: number) => string; label: string; height?: number;
}) {
  const rows = data.map((d) => ({ ...d, error: [d.value - d.low, d.high - d.value] }));
  return (
    <figure aria-label={label}>
      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={rows} margin={{ top: 8, right: 4, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis {...axis} dataKey="name" interval={0} tick={{ fill: INK, fontSize: 10 }} />
          <YAxis {...axis} axisLine={false} width={60} domain={domain} tickFormatter={format} />
          <Tooltip {...tooltip} cursor={{ fill: "#ffffff", fillOpacity: 0.04 }}
            formatter={(v, _name, item) => {
              const row = item.payload as EstimateBar;
              return [`${format(Number(v))} (95% CI ${format(row.low)} to ${format(row.high)})`, "Mean"];
            }} />
          <ReferenceLine y={0} stroke={INK} strokeOpacity={0.5} />
          <Bar dataKey="value" maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false}>
            {rows.map((r) => <Cell key={r.name} fill={r.color} />)}
            <ErrorBar dataKey="error" stroke="#e9ebee" strokeWidth={1.5} width={5} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </figure>
  );
}
