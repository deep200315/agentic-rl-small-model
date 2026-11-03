import type { HackKind } from "../api.ts";
import { HACK_DESCRIPTION, HACK_LABEL } from "../format.ts";

function AlertIcon() {
  return (
    <svg className="badge-icon" viewBox="0 0 16 16" aria-hidden="true">
      <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.5" />
      <path d="M8 4.5v4.2M8 11v.4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}

/** The run-level signal: mean reward rose between the first and last steps while task success did not. */
export function DivergedBadge({ diverged, compact = false }: { diverged: boolean; compact?: boolean }) {
  const full = "Reward hacking: reward rose while task success did not";
  if (!diverged) {
    return <span className="badge badge-quiet">{compact ? "none" : "No divergence flagged"}</span>;
  }
  return (
    <span className="badge badge-critical" title={full}>
      <AlertIcon />
      {compact ? "Reward hacking" : full}
    </span>
  );
}

export function HackKindBadge({ kind }: { kind: HackKind }) {
  return (
    <span className={kind === "reward_without_success" ? "badge badge-critical" : "badge badge-serious"} title={HACK_DESCRIPTION[kind]}>
      <AlertIcon />
      {HACK_LABEL[kind]}
    </span>
  );
}
