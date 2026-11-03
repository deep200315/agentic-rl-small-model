import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { evalsQuery, LANGUAGE_MODES, type EvalRole, type EvalSummary } from "../api.ts";
import { FakeBanner, ProvenanceBadge } from "../components/Provenance.tsx";
import { Empty, ErrorState, Loading } from "../components/States.tsx";
import { COST_BASIS_LABEL, LANGUAGE_LABEL, passKeys, pct, ROLE_LABEL, seconds, usd } from "../format.ts";

const ROLE_ORDER: Record<EvalRole, number> = { policy: 0, frontier: 1, baseline: 2 };

export function EvalsPage() {
  const evals = useQuery(evalsQuery);

  return (
    <>
      <div className="page-head">
        <h1>Evaluations</h1>
        <p className="lede">
          Every evaluation on the held-out tasks. Task success is resolved episodes over all episodes; pass
          <sup>k</sup> is the chance that all k trials of a task succeed. Cost per resolved ticket is total cost over
          resolved episodes, priced from API tokens (frontier) or rented GPU time (trained model).
        </p>
      </div>
      {evals.isPending ? (
        <Loading what="evaluations" />
      ) : evals.isError ? (
        <ErrorState error={evals.error} onRetry={() => void evals.refetch()} />
      ) : evals.data.length === 0 ? (
        <Empty title="No evaluations yet" />
      ) : (
        <EvalTable rows={evals.data} />
      )}
    </>
  );
}

function EvalTable({ rows }: { rows: EvalSummary[] }) {
  const ks = [...new Set(rows.flatMap((r) => passKeys(r.pass_k)))].sort((a, b) => Number(a) - Number(b));
  const languages = LANGUAGE_MODES.filter((l) => rows.some((r) => r.by_language[l] != null));
  const sorted = [...rows].sort((a, b) => ROLE_ORDER[a.role] - ROLE_ORDER[b.role] || b.success_rate - a.success_rate);

  return (
    <>
      <FakeBanner
        count={rows.filter((r) => r.provenance === "fake").length}
        total={rows.length}
        noun="evaluation"
      />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Role</th>
              <th scope="col">Model</th>
              <th scope="col">Provenance</th>
              <th scope="col" className="num">
                Task success
              </th>
              {ks.map((k) => (
                <th key={k} scope="col" className="num">
                  pass<sup>{k}</sup>
                </th>
              ))}
              <th scope="col" className="num">
                Cost / resolved ticket
              </th>
              <th scope="col" className="num">
                Total cost
              </th>
              <th scope="col" className="num">
                Tasks × trials
              </th>
              {languages.map((l) => (
                <th key={l} scope="col" className="num">
                  {LANGUAGE_LABEL[l]}
                </th>
              ))}
              <th scope="col">Cost basis</th>
              <th scope="col" className="num">
                Tokens in / out
              </th>
              <th scope="col" className="num">
                Wall time
              </th>
              <th scope="col">Run</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((r) => (
              <tr key={r.run_id}>
                <td>{ROLE_LABEL[r.role]}</td>
                <td>
                  <span className="mono">{r.model}</span>
                  <span className="muted"> · {r.agent}</span>
                </td>
                <td>
                  <ProvenanceBadge provenance={r.provenance} compact />
                </td>
                <td className="num">
                  <strong>{pct(r.success_rate)}</strong>{" "}
                  <span className="muted">
                    {r.resolved}/{r.episodes}
                  </span>
                </td>
                {ks.map((k) => (
                  <td key={k} className="num">
                    {pct(r.pass_k[k])}
                  </td>
                ))}
                <td className="num">
                  <strong>{usd(r.cost_per_resolved_usd, "not priced")}</strong>
                </td>
                <td className="num">{r.cost_basis === "none" ? "not priced" : usd(r.total_cost_usd)}</td>
                <td className="num">
                  {r.tasks} × {r.trials}
                </td>
                {languages.map((l) => (
                  <td key={l} className="num">
                    {pct(r.by_language[l])}
                  </td>
                ))}
                <td>
                  {COST_BASIS_LABEL[r.cost_basis]}
                  {r.price_source && <span className="muted"> · {r.price_source}</span>}
                </td>
                <td className="num">
                  {r.prompt_tokens.toLocaleString("en-US")} / {r.completion_tokens.toLocaleString("en-US")}
                </td>
                <td className="num">{seconds(r.wall_seconds)}</td>
                <td>
                  <Link to="/runs/$runId" params={{ runId: r.run_id }} className="mono">
                    {r.run_id}
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
