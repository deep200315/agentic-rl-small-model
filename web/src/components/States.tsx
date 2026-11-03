import type { ReactNode } from "react";
import { ApiError } from "../api.ts";

export function Loading({ what }: { what: string }) {
  return (
    <p className="state" role="status" aria-live="polite">
      Loading {what}…
    </p>
  );
}

export function ErrorState({ error, onRetry }: { error: Error; onRetry?: () => void }) {
  const offline = !(error instanceof ApiError) || error.status >= 500;
  return (
    <div className="state state-error" role="alert">
      <p className="state-title">Could not load data</p>
      <p className="state-detail">{error.message}</p>
      {offline && (
        <p className="state-detail">
          Is the API running on port 8008? Start it with <code>make run</code>.
        </p>
      )}
      {onRetry && (
        <button type="button" className="button" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

/** An empty state that says how to produce the missing data. */
export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="state">
      <p className="state-title">{title}</p>
      {children && <p className="state-detail">{children}</p>}
      <p className="state-detail">Make a set of runs with the fake model and judge:</p>
      <pre className="command">uv run arl demo</pre>
      <p className="state-detail">Then reload this page.</p>
    </div>
  );
}
