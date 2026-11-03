import { useId } from "react";
import { pct } from "../format.ts";

export interface Slope {
  label: string;
  color: string;
  first: number;
  final: number;
}

const W = 220;
const H = 132;
const M = { top: 10, right: 12, bottom: 22, left: 40 };

/** First-window vs last-window value for a few 0–1 rates, one line each. */
export function SlopeChart({ title, slopes }: { title: string; slopes: Slope[] }) {
  const titleId = useId();
  const plotH = H - M.top - M.bottom;
  const x0 = M.left + 8;
  const x1 = W - M.right - 8;
  const y = (v: number) => M.top + plotH - v * plotH;
  const desc = slopes.map((s) => `${s.label} from ${pct(s.first)} to ${pct(s.final)}`).join("; ");

  return (
    <svg className="slope" viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={titleId}>
      <title id={titleId}>{`${title}: ${desc}`}</title>
      {[0, 0.5, 1].map((t) => (
        <g key={t}>
          <line className="grid" x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} />
          <text className="tick" x={M.left - 6} y={y(t)} dy="0.32em" textAnchor="end">
            {pct(t, 0)}
          </text>
        </g>
      ))}
      <text className="tick" x={x0} y={H - 6} textAnchor="middle">
        first
      </text>
      <text className="tick" x={x1} y={H - 6} textAnchor="middle">
        final
      </text>
      {slopes.map((s) => (
        <g key={s.label} style={{ color: s.color }}>
          <line className="line" x1={x0} y1={y(s.first)} x2={x1} y2={y(s.final)} />
          <circle className="marker" cx={x0} cy={y(s.first)} r={4} />
          <circle className="marker" cx={x1} cy={y(s.final)} r={4} />
        </g>
      ))}
    </svg>
  );
}
