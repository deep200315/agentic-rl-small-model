import type { Provenance } from "../api.ts";

const FAKE_TITLE = "Numbers come from fake components (toy policy, fake judge, fake models), not from a real model.";

export function ProvenanceBadge({ provenance, compact = false }: { provenance: Provenance; compact?: boolean }) {
  if (provenance === "real") {
    return (
      <span className="badge badge-real" title="Measured on a real model run.">
        <span className="badge-dot" aria-hidden="true" />
        real
      </span>
    );
  }
  return (
    <span className="badge badge-fake" title={FAKE_TITLE}>
      <svg className="badge-icon" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M8 1.5 15 14H1z" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
        <path d="M8 6v4M8 11.6v.4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
      {compact ? "fake" : "fake — plumbing check, not a model result"}
    </span>
  );
}

/** Provenance of a number derived from several sources: fake if any source is fake. */
export function combined(...sources: (Provenance | undefined)[]): Provenance {
  return sources.some((s) => s !== "real") ? "fake" : "real";
}

export function FakeBanner({ count, total, noun = "run" }: { count: number; total?: number; noun?: string }) {
  if (count === 0) return null;
  const scope =
    total === undefined ? `This ${noun}` : count === total ? `Every ${noun} here` : `${count} of ${total} ${noun}s`;
  // "Every run here was" and "1 of 3 runs was" are singular; "2 of 3 runs were" is not.
  const singular = total === undefined || count === 1 || count === total;
  return (
    <p className="banner banner-fake">
      <strong>{scope}</strong> {singular ? "was" : "were"} made with fake components. Treat{" "}
      {total === undefined || count === 1 ? "its" : "their"} numbers as a check that the pipeline works, not as a
      measurement of any model. Real numbers come from the GPU runs.
    </p>
  );
}
