import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { runsQuery, type RunSummary } from "../api.ts";
import { DivergedBadge } from "../components/Badges.tsx";
import { FakeBanner, ProvenanceBadge } from "../components/Provenance.tsx";
import { Empty, ErrorState, Loading } from "../components/States.tsx";
import { pct, REWARD_LABEL, RUN_KIND_LABEL, when } from "../format.ts";

export function newestFirst(runs: RunSummary[]): RunSummary[] {
  return [...runs].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
}

export function RunsPage() {
  const runs = useQuery(runsQuery);

  return (
    <>
      <div className="page-head">
        <h1>Runs</h1>
        <p className="lede">
          Every training and evaluation run, newest first. Final numbers are the means over the last training step.
          Flagged episodes are the share the reward-hacking detector caught across the whole run.
        </p>
      </div>
      {runs.isPending ? (
        <Loading what="runs" />
      ) : runs.isError ? (
        <ErrorState error={runs.error} onRetry={() => void runs.refetch()} />
      ) : runs.data.length === 0 ? (
        <Empty title="No runs yet" />
      ) : (
        <>
          <FakeBanner count={runs.data.filter((r) => r.provenance === "fake").length} total={runs.data.length} />
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Run</th>
                  <th scope="col">Kind</th>
                  <th scope="col">Reward</th>
                  <th scope="col">Provenance</th>
                  <th scope="col">Model</th>
                  <th scope="col">Created</th>
                  <th scope="col" className="num">
                    Final step
                  </th>
                  <th scope="col" className="num">
                    Mean reward
                  </th>
                  <th scope="col" className="num">
                    Task success
                  </th>
                  <th scope="col" className="num">
                    Flagged episodes
                  </th>
                  <th scope="col">Hacking signal</th>
                </tr>
              </thead>
              <tbody>
                {newestFirst(runs.data).map((r) => (
                  <tr key={r.id}>
                    <td>
                      <Link to="/runs/$runId" params={{ runId: r.id }} className="mono strong-link">
                        {r.id}
                      </Link>
                    </td>
                    <td>{RUN_KIND_LABEL[r.kind]}</td>
                    <td>{r.reward_kind ? REWARD_LABEL[r.reward_kind] : <span className="muted">—</span>}</td>
                    <td>
                      <ProvenanceBadge provenance={r.provenance} compact />
                    </td>
                    <td className="mono">{r.model}</td>
                    <td>{when(r.created_at)}</td>
                    <td className="num">{r.final ? r.final.step : "—"}</td>
                    <td className="num">{pct(r.final?.mean_reward)}</td>
                    <td className="num">{pct(r.final?.success_rate)}</td>
                    <td className="num">
                      {r.hacking && r.hacking.episodes > 0 ? (
                        <>
                          {pct(r.hacking.flagged / r.hacking.episodes)}{" "}
                          <span className="muted">
                            {r.hacking.flagged}/{r.hacking.episodes}
                          </span>
                        </>
                      ) : (
                        "—"
                      )}
                    </td>
                    <td>{r.hacking ? <DivergedBadge diverged={r.hacking.diverged} compact /> : <span className="muted">—</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}
