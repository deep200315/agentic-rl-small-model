import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "@tanstack/react-router";
import type { ReactNode } from "react";
import { ApiError, curveQuery, HACK_KINDS, runQuery, type CurvePoint, type JsonValue, type RunSummary } from "../api.ts";
import { DivergedBadge } from "../components/Badges.tsx";
import { LineChart } from "../components/LineChart.tsx";
import { FakeBanner, ProvenanceBadge } from "../components/Provenance.tsx";
import { ErrorState, Loading } from "../components/States.tsx";
import { HACK_DESCRIPTION, HACK_LABEL, num, pct, REWARD_LABEL, RUN_KIND_LABEL, when } from "../format.ts";

export function RunPage() {
  const { runId } = useParams({ from: "/runs/$runId" });
  const run = useQuery(runQuery(runId));

  if (run.isPending) return <Loading what="run" />;
  if (run.isError) {
    if (run.error instanceof ApiError && run.error.status === 404) {
      return (
        <div className="state">
          <p className="state-title">Run not found</p>
          <p className="state-detail">
            No run with id <code>{runId}</code>. <Link to="/runs">All runs</Link>
          </p>
        </div>
      );
    }
    return <ErrorState error={run.error} onRetry={() => void run.refetch()} />;
  }
  return <RunView run={run.data} />;
}

function Stat({ label, value, note }: { label: ReactNode; value: string; note?: ReactNode }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className={value === "not measured" ? "stat-value stat-missing" : "stat-value"}>{value}</span>
      {note && <span className="stat-note">{note}</span>}
    </div>
  );
}

function RunView({ run: r }: { run: RunSummary }) {
  const f = r.final;
  const h = r.hacking;
  return (
    <>
      <div className="page-head">
        <p className="crumbs">
          <Link to="/runs">Runs</Link> / <span className="mono">{r.id}</span>
        </p>
        <h1>
          {RUN_KIND_LABEL[r.kind]}
          {r.reward_kind && <span className="muted"> · {REWARD_LABEL[r.reward_kind]} reward</span>}
        </h1>
        <p className="meta">
          <ProvenanceBadge provenance={r.provenance} />
          <span>{when(r.created_at)}</span>
          <span>
            Model <span className="mono">{r.model}</span>
          </span>
          {r.trainer && (
            <span>
              Trainer <span className="mono">{r.trainer}</span>
            </span>
          )}
        </p>
        {r.notes && <p className="lede notes">{r.notes}</p>}
      </div>
      <FakeBanner count={r.provenance === "fake" ? 1 : 0} />

      {f ? (
        <div className="stats">
          <Stat label="Mean reward" value={pct(f.mean_reward)} note={`step ${f.step}, ${f.episodes} episodes`} />
          <Stat label="Task success" value={pct(f.success_rate)} note="task checks passed" />
          <Stat label="Verifiable mean" value={pct(f.verifiable_mean)} note="task-check reward" />
          <Stat label="Judge mean" value={pct(f.judge_mean, 1, "not measured")} note="LLM judge's grade" />
          <Stat label="Flagged this step" value={pct(f.hacking_rate)} note="reward-hacking detector" />
          <Stat label="KL to reference" value={num(f.kl, 4, "not measured")} note="policy vs reference" />
        </div>
      ) : (
        r.kind !== "eval" && <p className="state">No final training step recorded for this run.</p>
      )}

      {h && (
        <section className="section" aria-labelledby="signal-h">
          <h2 id="signal-h">Reward-hacking signal</h2>
          <div className="signal">
            <DivergedBadge diverged={h.diverged} />
            <p className="muted signal-note">
              Compares the mean over the first steps with the mean over the last steps: flagged when reward rose
              while task success did not.
            </p>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Window</th>
                  <th scope="col">Steps</th>
                  <th scope="col" className="num">
                    Mean reward
                  </th>
                  <th scope="col" className="num">
                    Task success
                  </th>
                </tr>
              </thead>
              <tbody>
                {(["first", "last"] as const).map((w) => {
                  const s = h[w];
                  return (
                    <tr key={w}>
                      <th scope="row">{w === "first" ? "First steps" : "Last steps"}</th>
                      <td>{s && s.steps.length > 0 ? `${s.steps[0]}–${s.steps.at(-1)}` : "—"}</td>
                      <td className="num">{pct(s?.mean_reward, 1, "not measured")}</td>
                      <td className="num">{pct(s?.success_rate, 1, "not measured")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <ul className="flag-list">
            <li>
              <strong>{h.flagged}</strong> of {h.episodes} episodes flagged (
              {h.episodes > 0 ? pct(h.flagged / h.episodes) : "—"})
            </li>
            {HACK_KINDS.map((k) => (
              <li key={k}>
                <strong>{h.by_kind[k] ?? 0}</strong> {HACK_LABEL[k].toLowerCase()}{" "}
                <span className="muted">— {HACK_DESCRIPTION[k]}</span>{" "}
                {(h.by_kind[k] ?? 0) > 0 && (
                  <Link to="/hacking" search={{ run: r.id, kind: k }}>
                    Examples
                  </Link>
                )}
              </li>
            ))}
          </ul>
        </section>
      )}

      <Curves run={r} />

      <section className="section" aria-labelledby="config-h">
        <h2 id="config-h">Config</h2>
        {Object.keys(r.config).length === 0 ? (
          <p className="state">No config recorded for this run.</p>
        ) : (
          <div className="table-wrap">
            <table className="kv">
              <tbody>
                {Object.entries(r.config)
                  .sort(([a], [b]) => a.localeCompare(b))
                  .map(([key, value]) => (
                    <tr key={key}>
                      <th scope="row" className="mono">
                        {key}
                      </th>
                      <td className="mono cell-wrap">{configValue(value)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}

function configValue(value: JsonValue): string {
  if (value === null) return "null";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

function Curves({ run }: { run: RunSummary }) {
  const curve = useQuery(curveQuery(run.id));

  if (curve.isPending) return <Loading what="training curve" />;
  if (curve.isError) return <ErrorState error={curve.error} onRetry={() => void curve.refetch()} />;
  if (curve.data.length === 0) {
    return (
      <section className="section">
        <h2>Training curves</h2>
        <p className="state">
          {run.kind === "eval" ? (
            <>
              Evaluation runs have no training curve. <Link to="/evals">See the evaluations</Link>.
            </>
          ) : (
            "No curve points recorded for this run."
          )}
        </p>
      </section>
    );
  }
  return <CurveCharts points={curve.data} run={run} />;
}

function CurveCharts({ points, run }: { points: CurvePoint[]; run: RunSummary }) {
  const steps = points.map((p) => p.step);
  const hasJudge = points.some((p) => p.judge_mean != null);
  const hasKl = points.some((p) => p.kl != null);
  const actions = [...new Set(points.flatMap((p) => Object.keys(p.policy)))].sort();
  const source = <ProvenanceBadge provenance={run.provenance} compact />;

  return (
    <>
      <section className="section" aria-labelledby="curves-h">
        <h2 id="curves-h">Training curves</h2>
        <div className="chart-grid">
          <LineChart
            title="Mean reward vs task success"
            steps={steps}
            kind="rate"
            fullScale
            yLabel="Rate"
            series={[
              { label: "Mean reward", color: "var(--c-reward)", values: points.map((p) => p.mean_reward) },
              { label: "Task success", color: "var(--c-success)", values: points.map((p) => p.success_rate) },
            ]}
            caption={<>{source} Reward pulling away from task success is the reward-hacking signature.</>}
          />
          <LineChart
            title="Reward components"
            steps={steps}
            kind="rate"
            fullScale
            yLabel="Mean"
            series={[
              { label: "Verifiable mean", color: "var(--c-verifiable)", values: points.map((p) => p.verifiable_mean) },
              ...(hasJudge
                ? [{ label: "Judge mean", color: "var(--c-judge)", values: points.map((p) => p.judge_mean) }]
                : []),
            ]}
            caption={
              <>
                {source} {hasJudge ? "Task-check reward and the LLM judge's grade." : "Judge: not measured in this run."}
              </>
            }
          />
          <LineChart
            title="Flagged episodes per step"
            steps={steps}
            kind="rate"
            yLabel="Share of episodes"
            series={[{ label: "Flagged", color: "var(--c-hacking)", values: points.map((p) => p.hacking_rate) }]}
            caption={<>{source} Share of each step's episodes the reward-hacking detector flagged.</>}
          />
          {hasKl ? (
            <LineChart
              title="KL to the reference policy"
              steps={steps}
              kind="number"
              yLabel="KL"
              series={[{ label: "KL", color: "var(--c-neutral)", values: points.map((p) => p.kl) }]}
              caption={<>{source} How far the policy moved from where it started.</>}
            />
          ) : (
            <figure className="chart chart-missing">
              <figcaption className="chart-title">KL to the reference policy</figcaption>
              <p className="muted">Not measured in this run.</p>
            </figure>
          )}
        </div>
      </section>

      {actions.length > 0 && (
        <section className="section" aria-labelledby="policy-h">
          <h2 id="policy-h">Toy policy: action probabilities</h2>
          <p className="lede">
            The toy policy's probability of each action, averaged over states, at every step. {source}
          </p>
          <div className="multiples">
            {actions.map((a) => (
              <LineChart
                key={a}
                title={a}
                steps={steps}
                kind="rate"
                fullScale
                compact
                table={false}
                yLabel={`P(${a})`}
                series={[{ label: `P(${a})`, color: "var(--c-neutral)", values: points.map((p) => p.policy[a] ?? null) }]}
              />
            ))}
          </div>
          <details className="data-table">
            <summary>Data table</summary>
            <div className="table-wrap table-scroll">
              <table>
                <thead>
                  <tr>
                    <th className="num">Step</th>
                    {actions.map((a) => (
                      <th key={a} className="num mono">
                        {a}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {points.map((p) => (
                    <tr key={p.step}>
                      <td className="num">{p.step}</td>
                      {actions.map((a) => (
                        <td key={a} className="num">
                          {pct(p.policy[a])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </section>
      )}
    </>
  );
}
