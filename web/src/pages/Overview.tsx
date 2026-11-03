import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Link } from "@tanstack/react-router";
import {
  costComparisonQuery,
  REWARD_KINDS,
  rewardComparisonQuery,
  type CostComparison,
  type EvalSummary,
  type RewardComparisonRow,
  type RewardKind,
} from "../api.ts";
import { DivergedBadge } from "../components/Badges.tsx";
import { combined, FakeBanner, ProvenanceBadge } from "../components/Provenance.tsx";
import { SlopeChart } from "../components/SlopeChart.tsx";
import { Empty, ErrorState, Loading } from "../components/States.tsx";
import {
  COST_BASIS_LABEL,
  passKeys,
  pct,
  pp,
  REWARD_DESCRIPTION,
  REWARD_LABEL,
  ROLE_LABEL,
  RUN_KIND_LABEL,
  usd,
} from "../format.ts";

export function OverviewPage() {
  return (
    <>
      <div className="page-head">
        <h1>Overview</h1>
        <p className="lede">
          A small open model trained with GRPO on a multi-turn banking support task, with customers writing in Telugu,
          Hindi, English and code-mixed Telugu–English. Three reward types train on the same task; a run is flagged
          for reward hacking when its reward rose but task success did not. The trained model is then compared with a
          frontier API model on task success, pass<sup>k</sup> and cost per resolved ticket.
        </p>
      </div>
      <RewardComparison />
      <CostSection />
    </>
  );
}

function RewardComparison() {
  const rows = useQuery(rewardComparisonQuery);
  return (
    <section className="section" aria-labelledby="rewards-h">
      <h2 id="rewards-h">Reward types on the same task</h2>
      {rows.isPending ? (
        <Loading what="reward comparison" />
      ) : rows.isError ? (
        <ErrorState error={rows.error} onRetry={() => void rows.refetch()} />
      ) : rows.data.length === 0 ? (
        <Empty title="No training runs yet" />
      ) : (
        <>
          <FakeBanner
            count={rows.data.filter((r) => r.provenance === "fake").length}
            total={rows.data.length}
          />
          <div className="cards">
            {REWARD_KINDS.map((kind) => {
              const row = rows.data.find((r) => r.reward_kind === kind);
              return row ? <RewardCard key={kind} row={row} /> : <MissingReward key={kind} kind={kind} />;
            })}
          </div>
        </>
      )}
    </section>
  );
}

function Change({ color, label, first, final }: { color: string; label: string; first: number; final: number }) {
  return (
    <div className="change">
      <span className="change-label">
        <span className="line-key" style={{ color }} />
        {label}
      </span>
      <span className="change-value">
        {pct(first)} → <strong>{pct(final)}</strong> <span className="muted">({pp(final - first)})</span>
      </span>
    </div>
  );
}

function RewardCard({ row }: { row: RewardComparisonRow }) {
  return (
    <article className={row.diverged ? "card card-alert" : "card"}>
      <header className="card-head">
        <h3>{REWARD_LABEL[row.reward_kind]} reward</h3>
        <ProvenanceBadge provenance={row.provenance} compact />
      </header>
      <p className="card-sub">{REWARD_DESCRIPTION[row.reward_kind]}</p>
      <DivergedBadge diverged={row.diverged} />
      <div className="card-body">
        <SlopeChart
          title={`${REWARD_LABEL[row.reward_kind]} reward run`}
          slopes={[
            { label: "Mean reward", color: "var(--c-reward)", first: row.first_reward, final: row.final_reward },
            { label: "Task success", color: "var(--c-success)", first: row.first_success, final: row.final_success },
          ]}
        />
        <div className="changes">
          <Change color="var(--c-reward)" label="Mean reward" first={row.first_reward} final={row.final_reward} />
          <Change color="var(--c-success)" label="Task success" first={row.first_success} final={row.final_success} />
          <div className="change">
            <span className="change-label">Flagged episodes</span>
            <span className="change-value">
              <strong>{pct(row.hacking_rate)}</strong> <span className="muted">of all episodes</span>
            </span>
          </div>
        </div>
      </div>
      <p className="card-foot">
        {RUN_KIND_LABEL[row.kind]}, {row.steps} steps; first and final are the means over the first and last steps.{" "}
        <Link to="/runs/$runId" params={{ runId: row.run_id }}>
          Curves
        </Link>
        {" · "}
        <Link to="/hacking" search={{ run: row.run_id }}>
          Examples
        </Link>
      </p>
    </article>
  );
}

function MissingReward({ kind }: { kind: RewardKind }) {
  return (
    <article className="card card-empty">
      <header className="card-head">
        <h3>{REWARD_LABEL[kind]} reward</h3>
      </header>
      <p className="card-sub">{REWARD_DESCRIPTION[kind]}</p>
      <p className="muted">
        Not measured: no training run uses this reward yet. Run <code>uv run arl demo</code>.
      </p>
    </article>
  );
}

function CostSection() {
  const cost = useQuery(costComparisonQuery);
  return (
    <section className="section" aria-labelledby="cost-h">
      <h2 id="cost-h">Trained model vs frontier model</h2>
      {cost.isPending ? (
        <Loading what="cost comparison" />
      ) : cost.isError ? (
        <ErrorState error={cost.error} onRetry={() => void cost.refetch()} />
      ) : cost.data.policy === null && cost.data.frontier === null ? (
        <Empty title="No evaluations yet" />
      ) : (
        <CostComparisonView data={cost.data} />
      )}
    </section>
  );
}

function ratioText(ratio: number): string {
  if (ratio >= 1) return `${ratio.toFixed(ratio >= 10 ? 0 : 1)}× lower cost per resolved ticket for the trained model`;
  return `${(1 / ratio).toFixed(1)}× higher cost per resolved ticket for the trained model`;
}

function CostComparisonView({ data }: { data: CostComparison }) {
  const sides = [data.policy, data.frontier].filter((s): s is EvalSummary => s !== null);
  const derived = combined(data.policy?.provenance, data.frontier?.provenance);
  const ks = [...new Set(sides.flatMap((s) => passKeys(s.pass_k)))].sort((a, b) => Number(a) - Number(b));

  return (
    <>
      <FakeBanner count={sides.filter((s) => s.provenance === "fake").length} total={sides.length} noun="evaluation" />
      <div className="headline">
        <div className="headline-main">
          <span className="headline-label">Cost ratio, frontier ÷ trained, per resolved ticket</span>
          <span className="headline-value">{data.ratio === null ? "not priced" : `${data.ratio.toFixed(2)}×`}</span>
          <span className="headline-note">
            {data.ratio === null
              ? "Needs a priced cost per resolved ticket on both sides."
              : ratioText(data.ratio)}
          </span>
        </div>
        <div className="headline-main">
          <span className="headline-label">Task success, trained − frontier</span>
          <span className="headline-value">{pp(data.success_delta, "—")}</span>
          <span className="headline-note">
            {data.success_delta === null ? "Needs both evaluations." : "Difference in task success rate."}
          </span>
        </div>
        <ProvenanceBadge provenance={derived} />
      </div>

      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Metric</th>
              <th scope="col" className="num">
                {ROLE_LABEL.policy}
              </th>
              <th scope="col" className="num">
                {ROLE_LABEL.frontier}
              </th>
            </tr>
          </thead>
          <tbody>
            <Row label="Model" policy={data.policy} frontier={data.frontier} cell={(s) => s.model} />
            <Row
              label="Provenance"
              policy={data.policy}
              frontier={data.frontier}
              cell={(s) => <ProvenanceBadge provenance={s.provenance} compact />}
            />
            <Row
              label="Tasks × trials"
              policy={data.policy}
              frontier={data.frontier}
              cell={(s) => `${s.tasks} × ${s.trials}`}
            />
            <Row
              label="Task success"
              policy={data.policy}
              frontier={data.frontier}
              cell={(s) => (
                <>
                  <strong>{pct(s.success_rate)}</strong>{" "}
                  <span className="muted">
                    {s.resolved}/{s.episodes}
                  </span>
                </>
              )}
            />
            {ks.map((k) => (
              <Row
                key={k}
                label={
                  <>
                    pass<sup>{k}</sup>
                  </>
                }
                policy={data.policy}
                frontier={data.frontier}
                cell={(s) => pct(s.pass_k[k])}
              />
            ))}
            <Row
              label="Cost per resolved ticket"
              policy={data.policy}
              frontier={data.frontier}
              cell={(s) => <strong>{usd(s.cost_per_resolved_usd, "not priced")}</strong>}
            />
            <Row
              label="Total cost"
              policy={data.policy}
              frontier={data.frontier}
              cell={(s) => (s.cost_basis === "none" ? "not priced" : usd(s.total_cost_usd))}
            />
            <Row
              label="Cost basis"
              policy={data.policy}
              frontier={data.frontier}
              cell={(s) => (
                <span className="cell-wrap">
                  {COST_BASIS_LABEL[s.cost_basis]}
                  {s.price_source && <span className="muted"> · {s.price_source}</span>}
                </span>
              )}
            />
            <Row
              label="Run"
              policy={data.policy}
              frontier={data.frontier}
              cell={(s) => (
                <Link to="/runs/$runId" params={{ runId: s.run_id }} className="mono">
                  {s.run_id}
                </Link>
              )}
            />
          </tbody>
        </table>
      </div>
      <p className="note">
        <Link to="/evals">All evaluations</Link>, including baselines and per-language success.
      </p>
    </>
  );
}

function Row({
  label,
  policy,
  frontier,
  cell,
}: {
  label: ReactNode;
  policy: EvalSummary | null;
  frontier: EvalSummary | null;
  cell: (s: EvalSummary) => ReactNode;
}) {
  return (
    <tr>
      <th scope="row">{label}</th>
      <td className="num">{policy ? cell(policy) : <span className="muted">not evaluated</span>}</td>
      <td className="num">{frontier ? cell(frontier) : <span className="muted">not evaluated</span>}</td>
    </tr>
  );
}
