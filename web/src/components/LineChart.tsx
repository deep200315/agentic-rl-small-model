import { useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { num, pct } from "../format.ts";

export interface Series {
  label: string;
  /** CSS color for the line, e.g. "var(--c-reward)". */
  color: string;
  /** One value per step; null where the value was not measured. */
  values: (number | null)[];
}

interface Props {
  title: string;
  steps: number[];
  series: Series[];
  /** "rate" values are 0–1 fractions shown as percentages. */
  kind: "rate" | "number";
  yLabel: string;
  xLabel?: string;
  /** Fix the y scale to 0–100% (rates whose full range matters); otherwise it starts at 0 and fits the data. */
  fullScale?: boolean;
  compact?: boolean;
  /** Show a data table under the chart (the values without hovering). */
  table?: boolean;
  caption?: ReactNode;
}

function useWidth<T extends Element>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => entry && setWidth(entry.contentRect.width));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

/** About `count` evenly spaced round ticks that cover [lo, hi]. */
export function niceTicks(lo: number, hi: number, count: number, integer = false): number[] {
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  let step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  if (integer) step = Math.max(1, Math.round(step));
  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const out: number[] = [];
  for (let v = start; v <= end + step / 2; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

/** Path data for each unbroken run of measured values; nulls break the line. */
function segments(values: (number | null)[], x: (i: number) => number, y: (v: number) => number) {
  const paths: string[] = [];
  const singles: number[] = [];
  let run: number[] = [];
  const flush = () => {
    if (run.length === 1) singles.push(run[0]!);
    else if (run.length > 1) paths.push(run.map((i, j) => `${j ? "L" : "M"}${x(i)},${y(values[i]!)}`).join(""));
    run = [];
  };
  values.forEach((v, i) => (v == null ? flush() : run.push(i)));
  flush();
  return { paths, singles };
}

export function LineChart({
  title,
  steps,
  series,
  kind,
  yLabel,
  xLabel = "Training step",
  fullScale = false,
  compact = false,
  table = true,
  caption,
}: Props) {
  const [frameRef, width] = useWidth<HTMLDivElement>();
  const [active, setActive] = useState<number | null>(null);
  const titleId = useId();
  const descId = useId();

  const M = compact ? { top: 8, right: 14, bottom: 30, left: 44 } : { top: 12, right: 18, bottom: 44, left: 56 };
  const height = compact ? 132 : 240;
  const plotW = Math.max(0, width - M.left - M.right);
  const plotH = height - M.top - M.bottom;

  const measured = series.flatMap((s) => s.values.filter((v): v is number => v != null));
  let yt: number[];
  if (fullScale) {
    yt = niceTicks(0, 1, compact ? 2 : 4);
  } else {
    const lo = Math.min(0, ...measured);
    let hi = Math.max(lo, ...measured);
    if (hi <= lo) hi = lo + (kind === "rate" ? 0.1 : 1);
    yt = niceTicks(lo, hi, compact ? 2 : 4);
  }
  const yMin = yt[0]!;
  const yMax = yt.at(-1)!;
  const yStep = yt.length > 1 ? yt[1]! - yt[0]! : 1;

  const sMin = steps[0] ?? 0;
  const sLast = steps.at(-1) ?? 0;
  const xt = niceTicks(sMin, sLast > sMin ? sLast : sMin + 1, compact ? 3 : 6, true).filter(
    (t) => t >= sMin && t <= Math.max(sLast, sMin + 1),
  );
  const xMin = sMin;
  const xMax = Math.max(sLast, sMin + 1);

  const xOf = (step: number) => M.left + ((step - xMin) / (xMax - xMin)) * plotW;
  const xi = (i: number) => xOf(steps[i]!);
  const y = (v: number) => M.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const tickDigits = kind === "rate" ? (Number.isInteger(Number((yStep * 100).toPrecision(12))) ? 0 : 1) : 0;
  const tick = (v: number) => (kind === "rate" ? pct(v, tickDigits) : num(v, yStep < 0.01 ? 4 : yStep < 1 ? 2 : 0));
  const value = (v: number | null | undefined) => (kind === "rate" ? pct(v, 1, "not measured") : num(v, 4, "not measured"));

  const nearest = (px: number) => {
    let best = 0;
    steps.forEach((s, i) => {
      if (Math.abs(xOf(s) - px) < Math.abs(xOf(steps[best]!) - px)) best = i;
    });
    return best;
  };
  const onPointerMove = (e: PointerEvent<SVGSVGElement>) => {
    if (steps.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    setActive(nearest(e.clientX - rect.left));
  };
  const onKeyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    const last = steps.length - 1;
    const cur = active ?? last;
    const next =
      e.key === "ArrowLeft" ? Math.max(0, cur - 1)
      : e.key === "ArrowRight" ? Math.min(last, cur + 1)
      : e.key === "Home" ? 0
      : e.key === "End" ? last
      : null;
    if (next !== null) {
      e.preventDefault();
      setActive(next);
    }
  };

  const summary = series
    .map((s) => {
      const last = [...s.values].reverse().find((v) => v != null);
      return `${s.label} ends at ${value(last)}`;
    })
    .join("; ");
  const activeX = active === null ? 0 : xi(active);
  const tipAlign = activeX < 90 ? "start" : activeX > width - 90 ? "end" : "middle";

  return (
    <figure className={compact ? "chart chart-compact" : "chart"}>
      <figcaption className="chart-title">{title}</figcaption>
      <div ref={frameRef} className="chart-frame" style={{ height }}>
        {width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-labelledby={`${titleId} ${descId}`}
            tabIndex={0}
            onPointerMove={onPointerMove}
            onPointerLeave={() => setActive(null)}
            onFocus={() => setActive(steps.length - 1)}
            onBlur={() => setActive(null)}
            onKeyDown={onKeyDown}
          >
            <title id={titleId}>{title}</title>
            <desc id={descId}>
              {`${yLabel} by ${xLabel.toLowerCase()}, steps ${sMin} to ${sLast}. ${summary}. Use the arrow keys to read values.`}
            </desc>
            {yt.map((t) => (
              <g key={`y${t}`}>
                <line className="grid" x1={M.left} x2={M.left + plotW} y1={y(t)} y2={y(t)} />
                <text className="tick" x={M.left - 8} y={y(t)} dy="0.32em" textAnchor="end">
                  {tick(t)}
                </text>
              </g>
            ))}
            {xt.map((t) => (
              <text key={`x${t}`} className="tick" x={xOf(t)} y={M.top + plotH + 16} textAnchor="middle">
                {t}
              </text>
            ))}
            <line className="axis" x1={M.left} x2={M.left + plotW} y1={M.top + plotH} y2={M.top + plotH} />
            {!compact && (
              <>
                <text className="axis-title" x={M.left + plotW / 2} y={height - 6} textAnchor="middle">
                  {xLabel}
                </text>
                <text
                  className="axis-title"
                  transform={`translate(13 ${M.top + plotH / 2}) rotate(-90)`}
                  textAnchor="middle"
                >
                  {yLabel}
                </text>
              </>
            )}
            {series.map((s) => {
              const { paths, singles } = segments(s.values, xi, y);
              return (
                <g key={s.label} style={{ color: s.color }}>
                  {paths.map((d) => (
                    <path key={d} className="line" d={d} />
                  ))}
                  {singles.map((i) => (
                    <circle key={i} className="marker" cx={xi(i)} cy={y(s.values[i]!)} r={4} />
                  ))}
                </g>
              );
            })}
            {active !== null && (
              <g aria-hidden="true">
                <line className="crosshair" x1={activeX} x2={activeX} y1={M.top} y2={M.top + plotH} />
                {series.map((s) => {
                  const v = s.values[active];
                  return v == null ? null : (
                    <circle key={s.label} className="marker" style={{ color: s.color }} cx={activeX} cy={y(v)} r={4} />
                  );
                })}
              </g>
            )}
          </svg>
        )}
        {active !== null && (
          <div className={`chart-tip chart-tip-${tipAlign}`} style={{ left: activeX, top: M.top }} aria-hidden="true">
            <span className="tooltip-head">Step {steps[active]}</span>
            {series.map((s) => (
              <span key={s.label} className="tooltip-row">
                <span className="line-key" style={{ color: s.color }} />
                <strong className="tooltip-value">{value(s.values[active])}</strong>
                <span className="tooltip-label">{s.label}</span>
              </span>
            ))}
          </div>
        )}
      </div>
      {series.length > 1 && (
        <div className="legend">
          {series.map((s) => (
            <span key={s.label} className="legend-key">
              <span className="line-key" style={{ color: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      )}
      {caption && <p className="chart-caption">{caption}</p>}
      {table && (
        <details className="data-table">
          <summary>Data table</summary>
          <div className="table-wrap table-scroll">
            <table>
              <thead>
                <tr>
                  <th className="num">Step</th>
                  {series.map((s) => (
                    <th key={s.label} className="num">
                      {s.label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {steps.map((step, i) => (
                  <tr key={step}>
                    <td className="num">{step}</td>
                    {series.map((s) => (
                      <td key={s.label} className="num">
                        {kind === "rate" ? pct(s.values[i]) : num(s.values[i], 4)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </figure>
  );
}
